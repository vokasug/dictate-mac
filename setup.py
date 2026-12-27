"""py2app setup script for dictate-mac.

Builds ``dist/DictateMac.app`` — a macOS bundle that contains every
Python dependency (mlx + mlx_whisper, onnx-asr, silero_vad with its model,
sounddevice, rumps, pyobjc frameworks) and starts ``dictate_mac.cli:main``
as the entry point. ASR weights are NOT bundled; they download from
Hugging Face on the first launch on a new Mac.

Run via ``./build.sh`` (handles ``.icns`` generation + python path).

Notes / sharp edges
===================

* ``mlx.metallib`` (~162 MB binary blob) and the companion dylibs live
  at ``site-packages/mlx/lib/`` and are loaded at runtime via Apple's
  Metal C++ API. Listing ``mlx`` in ``OPTIONS['packages']`` mirrors the
  directory on disk inside the bundle, which is the copy ``mlx.core``
  resolves via ``importlib.resources``.
* ``silero_vad`` ships its model at ``silero_vad/data/*.onnx`` and
  resolves it at runtime via ``importlib.resources``. Listing
  ``silero_vad.data`` in ``packages`` is enough — py2app bundles
  non-``.py`` files inside packages automatically.
* ``sounddevice`` ships a native ``libportaudio.dylib`` as the private
  package ``_sounddevice_data``. ``dlopen()`` cannot load files that
  live inside ``python313.zip``, so the loader fails at startup. We
  extract ``_sounddevice_data`` after py2app finishes — see
  :func:`_extract_native_runtime_libs` below.
* ``py2app`` (≤0.28.x) refuses to run when ``distribution.install_requires``
  is non-empty. Modern setuptools copies ``[project] dependencies``
  from ``pyproject.toml`` straight into ``install_requires`` — see
  :func:`_noop_dependencies` below for the monkeypatch.
* No code signing (``setup.py`` does not call ``codesign``). Local use
  only — TCC permissions (Microphone, Accessibility, Input Monitoring)
  are granted to ``com.local.dictate-mac`` manually in System
  Settings → Privacy & Security.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path


def _noop_dependencies(dist, val, _root_dir=None):  # noqa: ANN001
    """Drop-in replacement that ignores ``dependencies`` from pyproject.

    ``py2app`` rejects a non-empty ``install_requires`` (it considers
    runtime deps out of scope for an app bundle — the app is meant to
    be self-contained, not pip-installed by the user). Modern
    setuptools pre-populates ``install_requires`` from
    ``[project] dependencies`` in ``pyproject.toml``. To keep the
    runtime dependency list in one canonical place (pyproject.toml for
    the dev install, setup.py for the bundle), we swap setuptools'
    applier with this no-op before :func:`setuptools.setup` runs.
    """
    return None


def _install_pyproject_compat() -> None:
    """Replace setuptools' ``[project] dependencies`` applier.

    Loaded eagerly — must run before any Distribution reads pyproject.
    """
    try:
        from setuptools.config import _apply_pyprojecttoml as _apt
    except ImportError:
        return
    # The applier dict lives at module level as ``PYPROJECT_CORRESPONDENCE``.
    # Replace the ``dependencies`` entry so it lands on the distribution
    # as an empty list — py2app bails out the moment it sees a
    # non-empty ``install_requires`` and we want a bundled .app, not a
    # pip-installable wheel.
    correspondence = getattr(_apt, "PYPROJECT_CORRESPONDENCE", None)
    if isinstance(correspondence, dict):
        correspondence["dependencies"] = _noop_dependencies


# modulegraph 0.19.x (used by py2app 0.28.x) recurses deeply through
# deeply-nested AST nodes in Python 3.13 wheels (mlx_whisper / torch
# paths). The default 1000-frame Python recursion limit trips well
# before modulegraph finishes. Bump it before importing setuptools so
# the new limit sticks through the whole build.
sys.setrecursionlimit(5000)


def _patch_py2app_for_ns_packages() -> None:
    """``mlx`` is a PEP 420 namespace package with no ``__init__.py``.

    py2app 0.28.x uses ``imp.find_module`` to resolve package paths,
    which raises ``ImportError`` for namespaces. We override
    ``BuildApp.get_bootstrap`` so it falls back to the namespace path
    derived from ``importlib``.
    """
    try:
        from importlib import util as _imputil
    except ImportError:
        return
    try:
        from py2app.build_app import py2app as _BuildApp
    except ImportError:
        return

    if getattr(_BuildApp.get_bootstrap, "_dictate_patched", False):
        return

    _orig = _BuildApp.get_bootstrap

    def get_bootstrap(self, bootstrap):  # type: ignore[no-redef]
        if isinstance(bootstrap, str) and not os.path.exists(bootstrap):
            spec = _imputil.find_spec(bootstrap)
            if spec is not None:
                # Prefer the package directory (submodule_search_locations)
                # — ``collect_packagedirs`` only keeps paths whose
                # ``os.path.exists`` is True AND that look like directories.
                # Returning ``__init__.py`` (a file path) makes the
                # downstream ``os.path.join(realpath(''), "")`` resolve to
                # a non-existent path and the package gets silently
                # dropped.
                if spec.submodule_search_locations:
                    for p in spec.submodule_search_locations:
                        if os.path.exists(p):
                            return p
                if spec.origin is not None and os.path.exists(spec.origin):
                    return spec.origin
            # Last resort: try the original imp-based lookup (may raise).
            return _orig(self, bootstrap)
        return _orig(self, bootstrap)

    get_bootstrap._dictate_patched = True  # type: ignore[attr-defined]
    _BuildApp.get_bootstrap = get_bootstrap


import os  # noqa: E402  — kept under the monkeypatch section

_patch_py2app_for_ns_packages()


_install_pyproject_compat()


try:
    from setuptools import setup
except ImportError:
    sys.stderr.write(
        "setuptools is required to run setup.py — install with "
        "`uv pip install setuptools` or activate a venv that has it.\n"
    )
    raise

PROJECT_ROOT = Path(__file__).resolve().parent

APP = ["src/dictate_mac/__main__.py"]
ICNS_FILE = PROJECT_ROOT / "assets" / "DictateMac.icns"

# Fallbacks for paths that are not one of the active build roots, but still
# identify a local account or an ephemeral build directory inside bytecode.
# They are applied only to Python code objects, never to arbitrary binaries:
# vendored wheels can legitimately contain a CI builder's path in debug data
# or an SBOM, and that is not the path of the machine producing this release.
_PATH_SEGMENT = r"[^/\s\"'()\[\]{},;:]+"
_USER_HOME_RE = re.compile(
    rf"/(?:Users|home)/{_PATH_SEGMENT}(?:/{_PATH_SEGMENT})*"
)
_BUILD_TMP_RE = re.compile(
    rf"/(?:private/)?var/folders/{_PATH_SEGMENT}/{_PATH_SEGMENT}"
    rf"/T(?:/{_PATH_SEGMENT})*"
)
_USER_HOME_BYTES_RE = re.compile(
    rb"/(?:Users|home)/[^/\s\"'()\[\]{},;:]+"
    rb"(?:/[^/\s\"'()\[\]{},;:]+)*"
)
_BUILD_TMP_BYTES_RE = re.compile(
    rb"/(?:private/)?var/folders/[^/\s\"'()\[\]{},;:]+"
    rb"/[^/\s\"'()\[\]{},;:]+/T(?:/[^/\s\"'()\[\]{},;:]+)*"
)


def _build_path_replacements() -> list[tuple[str, str]]:
    """Return build-host path prefixes and the neutral labels replacing them.

    The list is derived from the *current* build process rather than from
    the machine owner's name, so the same code works for any developer and
    CI runner. Prefixes are ordered longest-first so a project checkout
    inside ``$HOME`` becomes ``<project>`` instead of ``<home>/...``.
    """
    import sysconfig
    import tempfile

    replacements: dict[str, str] = {}

    def remember(path: object, label: str) -> None:
        if not isinstance(path, (str, os.PathLike)):
            return
        value = os.fspath(path).rstrip("/")
        if len(value) <= 1:
            return
        replacements.setdefault(value, label)

    remember(sys.prefix, "<venv>")
    remember(sys.exec_prefix, "<venv>")
    remember(sys.base_prefix, "<python>")
    remember(sys.base_exec_prefix, "<python>")
    remember(PROJECT_ROOT, "<project>")
    for key in ("abs_srcdir", "abs_builddir"):
        remember(sysconfig.get_config_var(key), "<build-src>")
    remember(os.environ.get("HOME"), "<home>")
    remember(Path.home(), "<home>")
    temporary_dir = tempfile.gettempdir()
    remember(temporary_dir, "<tmp>")
    remember(Path(temporary_dir).resolve(), "<tmp>")
    for key in ("TMPDIR", "TEMP", "TMP"):
        remember(os.environ.get(key), "<tmp>")

    return sorted(
        replacements.items(),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )


def _scrub_path_text(
    value: str, replacements: list[tuple[str, str]]
) -> str:
    for prefix, label in replacements:
        value = value.replace(prefix, label)
    value = _USER_HOME_RE.sub("<home>", value)
    return _BUILD_TMP_RE.sub("<tmp>", value)


def _scrub_path_bytes(
    value: bytes, replacements: list[tuple[str, str]]
) -> bytes:
    for prefix, label in replacements:
        value = value.replace(
            prefix.encode("utf-8"),
            label.encode("utf-8"),
        )
    value = _USER_HOME_BYTES_RE.sub(b"<home>", value)
    return _BUILD_TMP_BYTES_RE.sub(b"<tmp>", value)


def _sanitize_code_object(
    code: object, replacements: list[tuple[str, str]]
):
    """Recursively replace build-host paths in a code object."""
    import types

    def scrub_constant(value: object) -> tuple[object, bool]:
        if isinstance(value, str):
            scrubbed = _scrub_path_text(value, replacements)
            return scrubbed, scrubbed != value
        if isinstance(value, bytes):
            scrubbed = _scrub_path_bytes(value, replacements)
            return scrubbed, scrubbed != value
        if isinstance(value, types.CodeType):
            return _sanitize_code_object(value, replacements)
        if isinstance(value, tuple):
            items: list[object] = []
            changed = False
            for item in value:
                scrubbed_item, item_changed = scrub_constant(item)
                items.append(scrubbed_item)
                changed = changed or item_changed
            return tuple(items), changed
        if isinstance(value, frozenset):
            items = set()
            changed = False
            for item in value:
                scrubbed_item, item_changed = scrub_constant(item)
                items.add(scrubbed_item)
                changed = changed or item_changed
            return frozenset(items), changed
        return value, False

    filename = code.co_filename  # type: ignore[attr-defined]
    new_filename = filename
    if os.path.isabs(filename):
        # Absolute co_filenames leak the checkout/venv layout even after the
        # prefix itself is gone. The zip has no source tree to point at, so
        # a virtual basename is both sufficient and non-identifying.
        new_filename = f"<bytecode>/{Path(filename).name}"
    else:
        new_filename = _scrub_path_text(filename, replacements)

    constants: list[object] = []
    changed = new_filename != filename
    for value in code.co_consts:  # type: ignore[attr-defined]
        scrubbed_value, value_changed = scrub_constant(value)
        constants.append(scrubbed_value)
        changed = changed or value_changed

    if not changed:
        return code, False
    sanitized = code.replace(  # type: ignore[attr-defined]
        co_filename=new_filename,
        co_consts=tuple(constants),
    )
    return sanitized, True


def _bytecode_has_build_paths(
    data: bytes, replacements: list[tuple[str, str]]
) -> bool:
    if any(
        prefix.encode("utf-8") in data for prefix, _ in replacements
    ):
        return True
    return bool(
        _USER_HOME_BYTES_RE.search(data)
        or _BUILD_TMP_BYTES_RE.search(data)
    )


def _sanitize_pyc_bytes(
    data: bytes,
    replacements: list[tuple[str, str]] | None = None,
) -> tuple[bytes, bool]:
    """Scrub build-host paths embedded in one ``.pyc``/``.pyo`` payload.

    Removing ``__pycache__`` trees is not enough: py2app intentionally
    ships sourceless top-level modules, and a code object's constants can
    carry the build interpreter's prefix (notably
    ``_sysconfigdata__darwin_darwin.pyc``). Patch those constants instead
    of dropping the module, which would break ``sysconfig``.
    """
    import importlib.util
    import marshal
    import types

    if replacements is None:
        replacements = _build_path_replacements()
    if not _bytecode_has_build_paths(data, replacements):
        return data, False
    if len(data) <= 16:
        raise ValueError("bytecode payload is too short to have a pyc header")
    if data[:4] != importlib.util.MAGIC_NUMBER:
        raise ValueError(
            "cannot scrub bytecode compiled for another Python version"
        )

    # PEP 552 headers are 16 bytes (magic + flags + source metadata).
    # Keep the original header so zipimport still sees the same pyc kind.
    code = marshal.loads(data[16:])
    if not isinstance(code, types.CodeType):
        raise ValueError("pyc payload does not contain a code object")
    sanitized, changed = _sanitize_code_object(code, replacements)
    if not changed:
        return data, False
    return data[:16] + marshal.dumps(sanitized), True


def _sanitize_loose_bytecode(app_dist: Path) -> None:
    """Scrub build-host paths from sourceless ``.pyc`` files outside the zip."""
    replacements = _build_path_replacements()
    scrubbed: list[str] = []
    for pattern in ("*.pyc", "*.pyo"):
        for path in sorted(app_dist.rglob(pattern)):
            if path.is_symlink() or not path.is_file():
                continue
            original = path.read_bytes()
            cleaned, changed = _sanitize_pyc_bytes(original, replacements)
            if changed:
                path.write_bytes(cleaned)
                scrubbed.append(str(path.relative_to(app_dist)))
    if scrubbed:
        print(
            f"  scrubbed build-host paths from {len(scrubbed)} loose "
            f"bytecode file(s) (first: {scrubbed[0]})"
        )


def _assert_no_build_paths(app_dist: Path) -> None:
    """Fail the build if a final release file still exposes build paths.

    Checks every regular file and every member of every zip in the bundle,
    including compressed data that a plain filesystem grep would miss.
    """
    import io
    import zipfile

    replacements = _build_path_replacements()
    needles = [
        (prefix.encode("utf-8"), label) for prefix, label in replacements
    ]
    leaks: set[tuple[str, str]] = set()

    def scan(
        blob: bytes, location: str, *, bytecode: bool = False
    ) -> None:
        for needle, label in needles:
            if needle in blob:
                leaks.add((location, label))
        if bytecode:
            # Broader patterns catch stale build roots from a previous
            # interpreter or a temporary directory we did not derive above.
            if _USER_HOME_BYTES_RE.search(blob):
                leaks.add((location, "<home>"))
            if _BUILD_TMP_BYTES_RE.search(blob):
                leaks.add((location, "<tmp>"))

    for path in sorted(app_dist.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = str(path.relative_to(app_dist))
        data = path.read_bytes()
        is_bytecode = path.suffix.lower() in (".pyc", ".pyo")
        scan(data, relative, bytecode=is_bytecode)
        if path.suffix.lower() != ".zip":
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for info in archive.infolist():
                    member = f"{relative}:{info.filename}"
                    member_is_bytecode = info.filename.endswith(
                        (".pyc", ".pyo")
                    )
                    scan(
                        info.filename.encode("utf-8"),
                        member,
                        bytecode=member_is_bytecode,
                    )
                    if not info.is_dir():
                        scan(
                            archive.read(info),
                            member,
                            bytecode=member_is_bytecode,
                        )
        except zipfile.BadZipFile as exc:
            raise RuntimeError(
                f"cannot audit {relative}: invalid zip archive"
            ) from exc

    if leaks:
        details = "\n".join(
            f"  - {location} ({label})"
            for location, label in sorted(leaks)[:20]
        )
        extra = (
            f"\n  ... and {len(leaks) - 20} more"
            if len(leaks) > 20
            else ""
        )
        raise RuntimeError(
            "build-host path leak(s) detected in the release bundle:\n"
            f"{details}{extra}\n"
            "Scrub them before signing/uploading the release."
        )
    print("  privacy audit: no build-host paths in the bundle")


def _pre_patch_source_venv() -> dict[Path, Path]:
    """Replace source-venv wheel copies of stubbed modules BEFORE py2app
    scans the dependency graph.

    Why this exists
    ---------------

    py2app 0.28.x uses ``modulegraph`` to build the bundle's dependency
    graph via **static AST analysis**. It reads files from the active
    Python's ``site-packages``, not from any pre-existing bundle. If
    modulegraph sees ``from scipy import signal`` at the top of
    ``mlx_whisper/timing.py`` in the source venv, scipy enters the
    graph *before* ``setup.py`` ever returns — and ``OPTIONS['excludes']``
    cannot remove it (known py2app behavior: namespace packages
    reachable via ``sys.path`` are copied regardless of excludes).

    After setup() returns, our post-build ``_install_timing_stub()``
    overwrites ``mlx_whisper/timing.py`` inside the bundle with a
    raise-stub that does not import scipy. But the **graph was already
    built** with the original file in view, and the copy step that
    follows the graph builder has already pulled scipy onto disk in
    ``Contents/Resources/lib/python3.13/scipy/``.

    Confirmed at runtime: scipy is never imported by any module in
    the import chain (verified with ``sys.meta_path`` blocker →
    5/5 selftest PASS; also confirmed with ``scipy/`` physically
    removed from the source venv while running selftest).

    The fix
    -------

    Patch the source venv in-place **before** setup() runs:

    1. Save each file we are about to overwrite to ``<path>.bak``.
    2. Copy our stub from ``assets/_bundling/`` over the wheel file.
    3. Clear ``__pycache__/`` for the patched packages so the next
       ``import`` resolves to the new source.
    4. Return a ``{original_path: backup_path}`` map so the caller can
       restore the originals in a ``finally:`` clause — the venv must
       be left in a state where ``uv run dictate-mac`` (and the
       ``selftest`` in particular) still works.

    The post-build ``_install_silero_vad_stub()`` and
    ``_install_timing_stub()`` still run as belt-and-braces — they
    copy the same stubs into the *bundle* regardless of what the
    source venv now contains.
    """
    import site

    try:
        site_packages = Path(site.getsitepackages()[0])
    except IndexError:  # pragma: no cover — running outside a venv
        return {}

    stubs_dir = PROJECT_ROOT / "assets" / "_bundling"
    if not stubs_dir.is_dir():
        return {}

    saved: dict[Path, Path] = {}

    pairs = [
        # venv_relpath                stub_subpath (relative to stubs_dir)
        ("mlx_whisper/timing.py",     "mlx_whisper/timing.py"),
        ("silero_vad/__init__.py",    "silero_vad/__init__.py"),
        ("silero_vad/model.py",       "silero_vad/model.py"),
        ("silero_vad/utils_vad.py",   "silero_vad/utils_vad.py"),
    ]

    for venv_rel, stub_rel in pairs:
        target = site_packages / venv_rel
        if not target.exists():
            print(f"  pre-patch: {target} not in venv — skipping")
            continue
        stub_source = stubs_dir / stub_rel
        if not stub_source.is_file():
            print(f"  pre-patch: {stub_source} not found — skipping")
            continue

        backup = target.with_suffix(target.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(target, backup)
        shutil.copyfile(stub_source, target)
        saved[target] = backup
        print(f"  pre-patched venv {venv_rel} with stub")

    # Drop .pyc caches so the next import sees the new source.
    for sub in ("mlx_whisper", "silero_vad"):
        pycache = site_packages / sub / "__pycache__"
        if pycache.is_dir():
            shutil.rmtree(pycache)

    return saved


def _restore_source_venv(saved: dict[Path, Path]) -> None:
    """Reverse of :func:`_pre_patch_source_venv`.

    Called in a ``finally:`` clause from :func:`main` so the venv is
    left intact regardless of whether ``setup()`` succeeded. We copy
    the backup back, then unlink the ``.bak`` so we never accumulate
    stale backups across rebuilds. ``__pycache__/`` is also cleared
    so subsequent ``uv run dictate-mac`` invocations see the restored
    source rather than a stale compiled ``.pyc``.
    """
    for original, backup in saved.items():
        try:
            shutil.copyfile(backup, original)
        finally:
            try:
                backup.unlink()
            except FileNotFoundError:
                pass
        pycache = original.parent / "__pycache__"
        if pycache.is_dir():
            shutil.rmtree(pycache)
        print(f"  restored venv {original.relative_to(original.parent.parent)}")


def _extract_native_runtime_libs(app_dist: Path) -> None:
    """Reconcile on-disk packages and python313.zip for runtime use.

    py2app's default mode keeps most ``.pyc`` inside ``python313.zip``
    while also mirroring some packages as directories on disk. For
    packages that ship a native dylib (``_sounddevice_data`` carrying
    ``libportaudio.dylib``) the dylib must live on the filesystem —
    ``dlopen()`` cannot read inside the zip.

    Worse, packages that appear *both* in the zip AND on disk (e.g.
    the namespace package ``mlx`` — the dir has ``core.so``, the zip
    has the rest) confuse the import machinery: Python treats the
    zip's ``__init__.pyc`` as the package definition and never looks
    inside ``mlx/__pycache__`` or finds the on-disk ``core.so``. The
    result is ``ModuleNotFoundError: No module named 'mlx.core'``.

    This function:

    1. Copies ``_sounddevice_data`` (and any other native-lib carrier)
       from the zip to real directories.
    2. Removes ALL zip entries for ``mlx/`` so the namespace package
       is only visible through the on-disk directory (which has the
       ``core.cpython-313-darwin.so`` we need).
    3. Scrubs build-host paths from the code constants of every
       surviving top-level ``.pyc`` before writing the zip back.
    """
    import shutil
    import tempfile
    import zipfile

    lib_root = app_dist / "Contents" / "Resources" / "lib"
    candidates = [
        lib_root / "python3.13" / "python313.zip",
        lib_root / "python313.zip",
    ]
    zip_path = next((p for p in candidates if p.exists()), None)
    if zip_path is None:
        print(
            "  no python313.zip found — skipping extract step"
        )
        return

    extract_root = zip_path.parent

    # (prefix, mode) — 'extract' copies the package out of the zip;
    # 'remove' deletes the zip entries entirely (package stays where
    # py2app put it on disk).
    actions = {
        # sounddevice's _sounddevice_data package carries
        # libportaudio.dylib — dlopen cannot read inside the zip.
        "_sounddevice_data/": "extract",
        # mlx is shipped as a PEP 420 namespace package split between
        # the zip and the on-disk mirror — the disk copy contains the
        # C extension ``core.cpython-313-darwin.so``. Keeping the zip
        # copy too causes Python to bind to the zip version and miss
        # the .so. Drop the zip side entirely.
        "mlx/": "remove",
        "mlx-0.32.0.dist-info/": "remove",
        "mlx_metal-0.32.0.dist-info/": "remove",
        # scipy.optimize's __init__ performs a final submodule import
        # that breaks when invoked from inside the ZipImporter path —
        # the loader-time ``__getattr__`` chain returns a partial
        # module. The on-disk mirror is a real directory tree, so we
        # delete the zip copy to force Python through it.
        "scipy/": "remove",
        "scipy-": "remove",
        "numpy-": "remove",
        # numba triggers NumPy's runtime version check and the same
        # "partially initialized module" failure mode from the zip
        # path; identical fix.
        "numba/": "remove",
        "numba-": "remove",
        # The silero_vad stub is installed on disk only (see
        # _install_silero_vad_stub). Keeping any of the upstream
        # wheel's .pyc copies inside the zip would let ZipImporter
        # shadow our stub and re-introduce the torch dependency.
        "silero_vad/": "remove",
        "silero_vad-": "remove",
        # The mlx_whisper.timing stub is installed on disk only (see
        # _install_timing_stub). Same rationale: ZipImporter must
        # not find a cached .pyc that imports numba.
        "mlx_whisper/": "remove",
        "mlx_whisper-": "remove",
        # gigaam_multilingual_mlx is a pure-Python package mirrored on
        # disk via OPTIONS['packages']; drop the zip copy so ZipImporter
        # cannot shadow the on-disk mirror.
        "gigaam_multilingual_mlx/": "remove",
        "gigaam_multilingual_mlx-": "remove",
        # psutil is only imported by gigaam's file-transcription
        # service module, which _strip_bundle_junk removes from the
        # runtime path — nothing left imports it. psutil ships a C
        # extension that cannot load from inside the zip anyway, so
        # drop the entries entirely.
        "psutil/": "remove",
        "psutil-": "remove",
        # onnxruntime's pybind11_state.so + libonnxruntime.dylib must
        # live on disk (dlopen() can't read into a zip), and the rest
        # of the package follows for consistency. The on-disk mirror
        # is at lib/python3.13/onnxruntime/.
        "onnxruntime/": "remove",
        "onnxruntime-": "remove",
        "onnx_asr/": "remove",
        # certifi ships cacert.pem as a package data file. Inside the
        # zip, ``certifi.where()`` returns a path that does not exist
        # on the filesystem, so ``ssl.create_default_context(cafile=
        # certifi.where())`` — used by httpx (huggingface_hub) and
        # requests (API backend) — raises FileNotFoundError and every
        # HTTPS call fails. certifi is listed in OPTIONS['packages']
        # so py2app mirrors it on disk with cacert.pem; drop the zip
        # entries so ZipImporter cannot shadow the on-disk copy.
        "certifi/": "remove",
        "certifi-": "remove",
        # Heavy transitive wheels that should never be reached now
        # that silero_vad + mlx_whisper.timing are stubbed.
        # Stripping them from the zip keeps ZipImporter from finding
        # them even if the disk strip (_strip_bundle_junk) hasn't
        # finished yet.
        "llvmlite/": "remove",
        "llvmlite-": "remove",
        "sympy/": "remove",
        "sympy-": "remove",
        "networkx/": "remove",
        "networkx-": "remove",
    }

    extracted: list[str] = []
    removed_prefixes: list[str] = []

    # Additional zip prefixes/suffixes dropped in the same single
    # rewrite pass: stdlib test/ data, dSYM debug symbols, the heavy
    # transitive wheels the stubs made unreachable, and every
    # __pycache__/. Surviving top-level .pyc files (py2app deliberately
    # ships sourceless modules) still carry build-host strings in their
    # code constants — _sysconfigdata__darwin_darwin.pyc is the main
    # offender — so each one is scrubbed before it is written back.
    zip_strip_prefixes = (
        "test/",
        "objc/_objc.cpython-313-darwin.so.dSYM/",
        "mpmath/",
        "sympy",
        "networkx",
        "numba",
        "llvmlite",
        "scipy",
        "torch",
    )
    zip_strip_suffixes = ("/__pycache__/",)

    with zipfile.ZipFile(zip_path) as zf:
        for prefix, mode in actions.items():
            members = [n for n in zf.namelist() if n.startswith(prefix)]
            if not members:
                continue

            # Both 'extract' and 'remove' end up dropping the prefix
            # from the zip — 'extract' also writes the files out.
            removed_prefixes.append(prefix)

            if mode == "remove":
                # on-disk copy remains the source of truth
                continue

            # mode == "extract"
            for m in members:
                dest = extract_root / m
                if dest.is_symlink():
                    dest.unlink()
                elif dest.exists() and not dest.is_dir():
                    dest.unlink()
                # Clobber any py2app placeholder files left behind
                # (e.g. an empty ``_sounddevice_data`` file).
                ancestor = dest.parent
                while ancestor != extract_root:
                    if ancestor.is_file() or ancestor.is_symlink():
                        ancestor.unlink()
                    ancestor = ancestor.parent
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(dest, "wb") as out:
                    out.write(src.read())
                extracted.append(str(dest))

    # Rewrite the zip without the removed/stripped entries — the
    # ZipImporter would otherwise shadow the on-disk packages, and the
    # stdlib test/ + __pycache__ entries are dead weight either way.
    path_replacements = _build_path_replacements()
    sanitized_bytecode = 0
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=str(zip_path.parent), suffix=".tmp.zip"
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    drop_prefixes = tuple(removed_prefixes) + zip_strip_prefixes
    stripped: dict[str, int] = {}
    with zipfile.ZipFile(zip_path) as src, zipfile.ZipFile(
        tmp_path, "w", zipfile.ZIP_DEFLATED
    ) as dst:
        for item in src.infolist():
            matched = next(
                (p for p in drop_prefixes if item.filename.startswith(p)),
                None,
            )
            if matched is None:
                matched = next(
                    (
                        s
                        for s in zip_strip_suffixes
                        if item.filename.endswith(s)
                    ),
                    None,
                )
            if matched is not None:
                stripped[matched] = stripped.get(matched, 0) + 1
                continue
            payload = src.read(item.filename)
            if item.filename.endswith((".pyc", ".pyo")):
                payload, changed = _sanitize_pyc_bytes(
                    payload, path_replacements
                )
                if changed:
                    sanitized_bytecode += 1
            dst.writestr(item, payload)
    shutil.move(str(tmp_path), str(zip_path))
    extra = [
        f"{p} ({n} entries)"
        for p, n in stripped.items()
        if p not in removed_prefixes
    ]
    if extra:
        print(f"  stripped from python313.zip: {', '.join(extra)}")
    if sanitized_bytecode:
        print(
            f"  scrubbed build-host paths from {sanitized_bytecode} "
            "bytecode file(s) in python313.zip"
        )

    if extracted:
        print(
            f"  extracted {len(extracted)} native-lib files "
            f"(first: {extracted[0]!r})"
        )
    if removed_prefixes:
        print(
            f"  removed zip entries for: {', '.join(removed_prefixes)} "
            f"(only on-disk copy remains)"
        )


def _rewrite_boot_script(app_dist: Path) -> None:
    """Patch py2app's hardcoded build-time prefix in __boot__.py.

    py2app emits ``__boot__.py`` with a literal call:

        _site_packages('<build-time venv path>', ...)

    pointing at the **build machine's** virtualenv. When the bundle
    ships to another Mac (or even runs from a different working
    directory on the same one), that venv doesn't exist — every
    module load falls back to the system Python, which doesn't have
    mlx / silero_vad / etc.

    We rewrite the call to use ``os.environ['RESOURCEPATH']`` as the
    bundle root and prepend TWO site-package directories to ``sys.path``:

    * ``lib/python3.13`` — where py2app writes most packages
      (mlx, silero_vad, numpy, scipy, numba, ...)
    * ``lib`` itself — where py2app sometimes lands native-lib
      packages (e.g. sounddevice's ``_sounddevice_data``)

    A custom helper is inlined because py2app's ``_site_packages``
    only adds ``prefix/lib/pythonX.Y/site-packages`` — it can't add
    arbitrary multiple paths in a single call.
    """
    boot = (
        app_dist
        / "Contents/Resources/__boot__.py"
    )
    if not boot.exists():
        return

    original = boot.read_text()
    pattern = re.compile(
        r"_site_packages\(\s*['\"][^'\"]+['\"]\s*,[^)]*\)"
    )
    # We inline a tiny site-packages helper: import site, then walk
    # both candidate directories under RESOURCEPATH and add them via
    # site.addsitedir (which respects .pth files). We don't need the
    # _site_packages() function at all after this.
    replacement = (
        "import os as _os, site as _site, sys as _sys\n"
        "_rp = _os.environ['RESOURCEPATH']\n"
        "_pyver = 'python{}.{}'.format(*_sys.version_info[:2])\n"
        "for _p in (_os.path.join(_rp, 'lib', _pyver), _os.path.join(_rp, 'lib')):\n"
        "    if _os.path.isdir(_p): _site.addsitedir(_p)\n"
    )
    patched = pattern.sub(replacement, original, count=1)
    if patched == original:
        print(
            "  no hardcoded prefix found in __boot__.py — skipping "
            "boot-script rewrite (assumes py2app is portable already)"
        )
        return

    # py2app's ``_setup_openssl`` exports SSL_CERT_FILE / SSL_CERT_DIR
    # pointing at ``Resources/openssl.ca`` — a directory our
    # ``_strip_bundle_junk`` removes. httpx (huggingface_hub) honours
    # SSL_CERT_FILE via trust_env=True and then dies with
    # ``FileNotFoundError`` on every HTTPS call. Rewrite the helper to
    # keep openssl.ca when it exists and otherwise fall back to the
    # bundled certifi cacert.pem (guaranteed on disk — certifi is in
    # OPTIONS['packages']).
    openssl_pattern = re.compile(
        r"def _setup_openssl\(\):.*?\n_setup_openssl\(\)", re.DOTALL
    )
    openssl_replacement = (
        "def _setup_openssl():\n"
        "    import os, sys\n"
        "    resourcepath = os.environ['RESOURCEPATH']\n"
        "    pem = os.path.join(resourcepath, 'openssl.ca', 'cert.pem')\n"
        "    if os.path.exists(pem):\n"
        "        os.environ['SSL_CERT_FILE'] = pem\n"
        "        os.environ['SSL_CERT_DIR'] = os.path.join(\n"
        "            resourcepath, 'openssl.ca', 'certs')\n"
        "    else:\n"
        "        _pyver = 'python{}.{}'.format(*sys.version_info[:2])\n"
        "        cand = os.path.join(\n"
        "            resourcepath, 'lib', _pyver, 'certifi', 'cacert.pem')\n"
        "        if os.path.exists(cand):\n"
        "            os.environ['SSL_CERT_FILE'] = cand\n"
        "        else:\n"
        "            os.environ.pop('SSL_CERT_FILE', None)\n"
        "        os.environ.pop('SSL_CERT_DIR', None)\n"
        "_setup_openssl()"
    )
    patched, n_openssl = openssl_pattern.subn(openssl_replacement, patched, count=1)
    if n_openssl:
        print(
            "  patched _setup_openssl in __boot__.py to fall back to "
            "bundled certifi cacert.pem"
        )
    else:
        print(
            "  WARNING: _setup_openssl block not found in __boot__.py — "
            "SSL_CERT_FILE may point at the stripped openssl.ca"
        )

    boot.write_text(patched)
    print("  patched __boot__.py to use RESOURCEPATH for both "
          "lib/pythonX.Y and lib/ (catches _sounddevice_data)")


def _strip_info_plist_paths(app_dist: Path) -> None:
    """Strip build-machine paths from Info.plist and re-sign the bundle.

    py2app writes the build-time venv's ``python`` absolute path into
    ``PythonInfoDict.PythonExecutable`` (e.g.
    ``<build-time venv path>``). That string carries the developer's
    macOS username out of the build environment and into every shipped
    bundle. ``__boot__.py`` no longer consults this field — it resolves
    its interpreter via ``os.environ['RESOURCEPATH']`` — so we can
    safely overwrite the value with the ``@executable_path`` placeholder
    that ``PyRuntimeLocations`` already references.

    Modifying ``Info.plist`` after py2app sealed the bundle breaks the
    embedded code-signature's ``Info.plist`` hash. Gatekeeper then
    rejects the bundle at every ``spctl --assess`` and — more
    importantly for users — refuses TCC permission prompts at runtime,
    which manifests as a silent mic-denied state. We therefore re-sign
    the bundle with ``codesign --force --deep --sign -`` immediately
    after the patch.

    Signing is unconditional: the post-build pipeline has already modified
    resources inside the bundle, so even an already-clean ``Info.plist``
    still needs a fresh signature.
    """
    import re as _re
    import subprocess

    plist = app_dist / "Contents" / "Info.plist"
    if not plist.exists():
        return

    original = plist.read_text()
    pattern = _re.compile(
        r"(<key>PythonExecutable</key>\s*<string>)(/Users/[^<\"']+)(</string>)"
    )
    replacement = (
        r"\1@executable_path/../Frameworks/Python.framework/Versions/3.13/Python\3"
    )
    patched, n = pattern.subn(replacement, original, count=1)
    if n:
        plist.write_text(patched)
        print(
            f"  rewrote PythonExecutable in Info.plist to @executable_path "
            f"({n} occurrence)"
        )
    else:
        print("  no PythonExecutable path leak in Info.plist")

    # Post-build edits invalidate the embedded code-signature (it hashes
    # Info.plist and the resources we rewrote). Re-apply ad-hoc signing so
    # Gatekeeper sees a consistent bundle. Without this, ``spctl --assess``
    # rejects the bundle, and TCC silently denies permission prompts at
    # runtime.
    try:
        subprocess.run(
            [
                "codesign",
                "--force",
                "--deep",
                "--sign", "-",
                str(app_dist),
            ],
            check=True,
            capture_output=True,
        )
        print(f"  re-signed {app_dist.name} with ad-hoc signature "
              f"(Gatekeeper-consistent)")
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        print(f"  WARNING: codesign re-sign failed: {stderr}")


def _install_silero_vad_stub(app_dist: Path) -> None:
    """Replace the bundled ``silero_vad`` package with a numpy+onnxruntime stub.

    The upstream wheel requires torch and defaults to the JIT model,
    which ends up transitively pulling ``libtorch_cpu.dylib`` (~263 MB
    on disk) into the bundle even though dictation only invokes
    ``silero_vad.load_silero_vad()`` and ``get_speech_timestamps()``.

    We replace ``silero_vad/{__init__,utils_vad,model}.py`` with a pure
    numpy + onnxruntime implementation that targets the ONNX model
    variant only (``silero_vad.onnx``). The replacement is loaded from
    ``assets/_bundling/silero_vad/*`` so the upstream wheel continues to
    be used by the venv install — only the bundle gets the stub.

    After this step:

    * Bundle's ``import silero_vad`` → our stub (no torch, no torchaudio).
    * Bundle's ``from silero_vad import load_silero_vad`` / ``get_speech_timestamps``
      keep the same call signatures as upstream.
    * ``silero_vad.data`` still ships ``silero_vad.onnx`` (one model,
      ~2 MB); the JIT model + extra ONNX variants are stripped via
      ``_strip_bundle_junk()``.

    Caveat: ``vad_forward`` (the streaming per-chunk variant) calls
    ``model(chunk, sr)`` for each 512-sample window at 16 kHz. Our
    stub returns a numpy ndarray whose ``.item()`` returns the speech
    probability, exactly matching upstream's behavior.
    """
    target_dir = (
        app_dist
        / "Contents/Resources/lib/python3.13/silero_vad"
    )
    if not target_dir.exists():
        print(
            "  no bundled silero_vad/ — skipping stub install "
            "(may have been excluded from packages)"
        )
        return

    stub_dir = (
        PROJECT_ROOT / "assets" / "_bundling" / "silero_vad"
    )
    if not stub_dir.is_dir():
        print(f"  WARNING: {stub_dir} not found; skipping silero_vad stub")
        return

    # Replace the .py files; keep the on-disk data/ directory as-is so
    # importlib.resources can still find silero_vad.onnx.
    written: list[str] = []
    for src in sorted(stub_dir.glob("*.py")):
        dst = target_dir / src.name
        shutil.copyfile(src, dst)
        written.append(dst.name)

    # Drop any .py files that are part of the upstream wheel but not
    # part of our stub (tinygrad_model.py — silero-vad's alternate
    # inference backend we don't call).
    stub_filenames = {p.name for p in stub_dir.glob("*.py")}
    for entry in list(target_dir.iterdir()):
        if (
            entry.is_file()
            and entry.suffix == ".py"
            and entry.name not in stub_filenames
        ):
            entry.unlink()

    # Strip pyc cache so the bundle imports our stub instead of any
    # cached .pyc from the wheel.
    pycache = target_dir / "__pycache__"
    if pycache.is_dir():
        shutil.rmtree(pycache)
    utils_pycache = target_dir / "utils_vad" / "__pycache__"
    if utils_pycache.is_dir():  # pragma: no cover
        shutil.rmtree(utils_pycache)

    print(
        f"  installed silero_vad stub at {target_dir} "
        f"(files: {', '.join(written)}; no torch/torchaudio required)"
    )


def _install_timing_stub(app_dist: Path) -> None:
    """Replace the bundled ``mlx_whisper.timing`` with a raise-stub.

    The real ``timing.py`` has top-level ``import numba`` and
    ``from scipy import signal``. Even though we never call
    ``add_word_timestamps`` (passes ``word_timestamps=False`` to
    ``mlx_whisper.transcribe``), the top-level ``from .timing import
    add_word_timestamps`` in ``mlx_whisper.transcribe`` causes
    ``modulegraph`` to drag numba + scipy + llvmlite + sympy into the
    bundle (~265 MB).

    The stub replaces the file with a single ``add_word_timestamps``
    function that raises. After this step the import succeeds and the
    dependency chain is broken.
    """
    target = (
        app_dist
        / "Contents/Resources/lib/python3.13/mlx_whisper/timing.py"
    )
    if not target.exists():
        print(
            "  bundled mlx_whisper/timing.py not found — skipping "
            "timing stub install (likely excluded from packages)"
        )
        return

    stub_path = (
        PROJECT_ROOT
        / "assets"
        / "_bundling"
        / "mlx_whisper"
        / "timing.py"
    )
    if not stub_path.is_file():
        print(f"  WARNING: {stub_path} not found; skipping timing stub")
        return

    shutil.copyfile(stub_path, target)

    # Drop the cached .pyc so the interpreter sees the new file.
    parent = target.parent / "__pycache__"
    cached = parent / "timing.cpython-313.pyc" if parent.is_dir() else None
    if cached is not None and cached.exists():
        cached.unlink()

    print(
        f"  installed mlx_whisper.timing stub at {target} "
        "(no numba/scipy/llvmlite needed; word_timestamps unsupported)"
    )


def _strip_bundle_junk(app_dist: Path) -> None:
    """Drop directories that py2app shipped but the runtime does not need.

    The bundle is built around the strict subset of dependencies
    ``dictate_mac.audio`` actually invokes (numpy, sounddevice,
    onnxruntime-backed silero_vad and onnx-asr, mlx-whisper-on-mlx,
    huggingface_hub, pyobjc-framework-{Quartz, Cocoa}, rumps). Anything else that
    modulegraph pulled in via transitive imports is fair game.

    Targets removed (relative to ``Contents/Resources/lib/python3.13/``
    unless noted otherwise):

    * ``torch/`` sub-packages plus ``torch-*.dist-info/`` — unreachable
      once the silero_vad stub no longer touches torch.

    * ``scipy/`` — unreachable after the ``mlx_whisper.timing`` stub
      broke the modulegraph chain; the catch-all entry is a guard in
      case a graph regression ever lands it on disk again.

    * ``numba/``, ``llvmlite/``, ``sympy/``, ``networkx/`` and their
      dist-infos — pulled by torch / hf_xet, never imported at runtime.

    * ``onnxruntime/transformers``, ``onnxruntime/quantization``,
      ``onnxruntime/tools``, ``onnxruntime/backend``,
      ``onnxruntime/datasets`` — extra onnxruntime tools that the
      runtime does not call into.

    * All ``*.dSYM/`` directories — Apple-style debug symbols shipped
      by some wheels; not needed at runtime.

    * Silero-vad model variants we don't use:
      ``silero_vad.jit``, ``silero_vad_16k.safetensors``,
      ``silero_vad_16k_op15.onnx``, ``silero_vad_16k_sequence.onnx``,
      ``silero_vad_half.onnx`` and ``silero_vad_op18_ifless.onnx``.
      We keep ``silero_vad.onnx``.

    * Top-level duplicates of ``mlx.metallib``, ``libmlx.dylib`` and
      ``libjaccl.dylib`` that py2app's dylib scan also drops into
      ``Contents/Resources/`` — the on-disk mirror at
      ``lib/python3.13/mlx/lib/`` is the copy ``mlx.core`` resolves.

    The python313.zip rewrite (stdlib ``test/``, zip-shadowed packages,
    ``__pycache__`` entries) lives in ``_extract_native_runtime_libs``
    so the zip is rewritten exactly once per build.

    The post-build step is idempotent: missing targets are silently
    skipped.
    """
    lib_root = app_dist / "Contents" / "Resources" / "lib" / "python3.13"

    # (lib_root-relative path, description) — directories to remove
    # in-place. None means "doesn't exist; skip silently".
    disk_deletions = [
        # torch — entire tree once silero_vad no longer references it.
        # py2app split torch between zip and disk originally; we keep
        # a no-op entry-point if anything imports torch by accident,
        # but we strip what's still around at this point.
        ("torch/_inductor", "torch JIT/AOT compiler (inductor)"),
        ("torch/_dynamo", "torch dynamo tracer"),
        ("torch/distributed", "torch.distributed"),
        ("torch/bin", "torch C++ binaries"),
        ("torch/testing", "torch.testing"),
        ("torch/fx", "torch FX graph tracer"),
        ("torch/ao", "torch.ao (quantization)"),
        ("torch/optim", "torch.optim"),
        ("torch/onnx", "torch.onnx exporter"),
        ("torch/include", "torch C++ headers"),
        ("torch/__pycache__", "torch bytecode cache"),
        ("torch/jit", "torch.jit (already unreachable)"),
        ("torch/autograd", "torch.autograd"),
        ("torch/backends", "torch.backends"),
        ("torch/signal", "torch.signal"),
        ("torch/utils/benchmark", "torch.utils.benchmark"),
        ("torch/utils/checkpoint", "torch.utils.checkpoint"),
        ("torch/utils/data", "torch.utils.data"),
        ("torch/utils/deterministic", "torch.utils.deterministic"),
        ("torch/utils/flop_counter", "torch.utils.flop_counter"),
        ("torch/utils/_sympy", "torch sympy helpers"),
        ("torch/utils/_pytree", "torch pytree helpers (NUMA/CCP only)"),
        ("torch/futures", "torch.futures"),
        ("torch/_higher_order_ops", "torch higher-order ops"),
        ("torch/_inductor/codegen", "torch.inductor codegen"),
        ("torch/_inductor/codegen/cuda", "torch.inductor CUDA codegen"),
        # scipy — the runtime never imports it (the source-venv
        # pre-patch in main() cuts the modulegraph chain at
        # mlx_whisper.timing before py2app scans, so scipy normally
        # never lands on disk at all). Catch-all guard only.
        ("scipy", "scipy (unreachable after the timing stub)"),
        # sympy — gone after scipy is gone.
        # (handled via disk + zip wildcards below)
        # numba — entire package (we never JIT-compile anything).
        ("numba", "numba (llvmlite-backed JIT)"),
        # llvmlite — paired with numba.
        ("llvmlite", "llvmlite (LLVM bindings for numba)"),
        # networkx — pulled by hf_xet for graph ops.
        ("networkx", "networkx (graph library; hf_xet uses it)"),
        # onnxruntime sub-tools we don't call.
        ("onnxruntime/transformers", "onnxruntime.transformers"),
        ("onnxruntime/quantization", "onnxruntime.quantization"),
        ("onnxruntime/tools", "onnxruntime.tools"),
        ("onnxruntime/backend", "onnxruntime.backend"),
        ("onnxruntime/datasets", "onnxruntime.datasets"),
        # numpy — drop the test directories, the f2py Fortran wrapper
        # generator, and the random _examples/ directory which contains
        # numba/cython/cffi example kernels we never invoke. Runtime
        # imports nothing here.
        ("numpy/_core/tests", "numpy._core.tests (pytest data)"),
        ("numpy/lib/tests", "numpy.lib.tests (pytest data)"),
        ("numpy/f2py", "numpy.f2py (Fortran wrapper generator)"),
        ("numpy/random/_examples", "numpy random example kernels"),
        # numpy also ships C headers and a static libnpymath.a — both
        # needed only for downstream C extensions building against
        # numpy. Our bundle has no such build step.
        ("numpy/_core/include", "numpy C headers (.h) for downstream"),
        # Typing-related directories mix static .pyi stubs with runtime
        # modules. Keep ``numpy/typing`` for onnx-asr and ``numpy/_typing``
        # for numpy.linalg; strip only directories that selftest proves
        # unreachable. ``numpy/_utils`` and ``numpy/matrixlib`` also stay
        # for numpy._globals and numpy.lib respectively.
        ("numpy/strings", "numpy.strings (stubs)"),
        ("numpy/char", "numpy.char (legacy + stubs)"),
        ("numpy/core", "numpy.core (legacy compat shim + stubs)"),
        ("numpy/rec", "numpy.rec (record arrays + stubs)"),
        ("numpy/ctypeslib", "numpy.ctypeslib (stubs + ctypes helper)"),
        ("numpy/dtypes", "numpy.dtypes (compatibility alias)"),
        ("numpy/exceptions", "numpy.exceptions (compatibility alias)"),
        ("numpy/ma", "numpy.ma (masked arrays — not used)"),
        ("numpy/polynomial", "numpy.polynomial (not used)"),
        # mlx ships a heavy C++ Metal header tree used only when
        # building C extensions against mlx. Runtime never touches it;
        # the actual ``mlx.core`` C extension loads via ``dlopen`` of
        # ``libmlx.dylib`` + ``mlx.metallib``.
        ("mlx/include", "mlx C++ headers (build-only)"),
        # Quartz — Quartz/CoreGraphics is the only Quartz submodule our
        # code calls (CGEvent tap + CGEventKeyboardSetUnicodeString).
        # DO NOT strip CoreVideo, PDFKit, or ImageKit: their modules
        # are imported by ``Quartz.__init__`` for namespace export
        # resolution and cause a "circular import" error at
        # ``from Quartz import ...`` time if any of them is missing.
        # The ~530 KB cost is unavoidable.
        # lib-dynload/objc — keep. py2app 0.28.x does NOT copy the ``objc/`` package's
        # ``_objc.cpython-313-darwin.so`` into the bundle at all; the
        # only copy of the C extension ends up under
        # ``lib-dynload/objc/_objc.so``. When the bundle's hotkey tap
        # imports Quartz, ``Quartz.CoreGraphics._metadata`` does
        # ``import objc`` which transitively triggers
        # ``import objc._objc`` — that lookup ONLY succeeds via the
        # lib-dynload/objc/ path. Removing it produces
        # ``'objc/_objc.so' not found`` at runtime and the tap
        # thread dies. Keep the 1.6 MB.
        # mlx_whisper — drop three modules that the bundle's runtime
        # path does not call: torch_whisper (alternative torch
        # backend), writers (SRT/VTT/TSV), cli (`python -m
        # mlx_whisper`). Selftest 5/5 PASS after stripping.
        ("mlx_whisper/torch_whisper.py", "mlx_whisper torch backend"),
        ("mlx_whisper/writers.py", "mlx_whisper SRT/VTT writers"),
        ("mlx_whisper/cli.py", "mlx_whisper CLI"),
        # huggingface_hub — drop dead subtrees we don't call at
        # runtime. Verified safe: our import path (snapshot_download)
        # only uses hf_api / file_download / _snapshot_download /
        # utils.* / _local_folder / _buckets / _commit_api /
        # _upload_pipeline / _upload_large_folder / repocard* (the
        # last six are imported indirectly by _snapshot_download at
        # module load, even though we never *call* them). The drop
        # list below removes only confirmed-unused subtrees:
        # CLI, Inference API, Hub serialization helpers, the
        # user-class Mixin.
        ("huggingface_hub/cli", "huggingface-cli (terminal tool)"),
        ("huggingface_hub/inference", "HF Inference API client"),
        ("huggingface_hub/serialization", "HF save/load model helpers"),
        ("huggingface_hub/hub_mixin.py", "user-class Mixin (we don't subclass)"),
        # gigaam_multilingual_mlx — keep only the runtime modules the
        # dictation path imports: __init__ / _version / model / config /
        # artifacts / quantization. Drop the CLI, the local HTTP server,
        # the file-transcription service (the only psutil importer),
        # the ffmpeg audio decoder, and the benchmark/conversion
        # tooling — none of them are reachable from dictate_mac.
        ("gigaam_multilingual_mlx/__main__.py", "gigaam __main__ entry"),
        ("gigaam_multilingual_mlx/cli.py", "gigaam CLI"),
        ("gigaam_multilingual_mlx/dev_cli.py", "gigaam dev CLI"),
        ("gigaam_multilingual_mlx/server.py", "gigaam HTTP server"),
        ("gigaam_multilingual_mlx/openai_schema.py", "gigaam server schemas"),
        ("gigaam_multilingual_mlx/service.py", "gigaam file service (psutil)"),
        ("gigaam_multilingual_mlx/outputs.py", "gigaam SRT/VTT writers"),
        ("gigaam_multilingual_mlx/audio.py", "gigaam ffmpeg decoder"),
        ("gigaam_multilingual_mlx/normalization.py", "gigaam text normalizer"),
        ("gigaam_multilingual_mlx/convert.py", "gigaam torch converter"),
        ("gigaam_multilingual_mlx/evaluate.py", "gigaam jiwer evaluator"),
        ("gigaam_multilingual_mlx/parity.py", "gigaam parity checker"),
        ("gigaam_multilingual_mlx/reports.py", "gigaam benchmark reports"),
        ("gigaam_multilingual_mlx/multilingual_benchmark.py", "gigaam benchmark"),
        ("gigaam_multilingual_mlx/parakeet_benchmark.py", "gigaam benchmark"),
        ("gigaam_multilingual_mlx/whisper_benchmark.py", "gigaam benchmark"),
        ("gigaam_multilingual_mlx/pytorch_benchmark.py", "gigaam benchmark"),
    ]

    # Top-level dist-info directories to drop. Matched by prefix.
    disk_distinfo_prefixes = (
        "torch-2.13.0.dist-info",
        "torchgen-",
        "numba-",
        "llvmlite-",
        "sympy-",
        "scipy-",
        "networkx-",
        "onnxruntime-",
    )

    # Silero-vad models we don't use. Keep only silero_vad.onnx.
    # py2app writes the data package in TWO places under lib_root:
    # (a) `silero_vad.data/` as a sibling of `silero_vad/` (the format
    #     importlib.resources uses).
    # (b) `silero_vad/data/` as a subdirectory of the silero_vad package.
    silero_data_dirs = [
        lib_root / "silero_vad.data",
        lib_root / "silero_vad" / "data",
    ]
    silero_models_to_remove = [
        "silero_vad.jit",
        "silero_vad_16k.safetensors",
        "silero_vad_16k_op15.onnx",
        "silero_vad_16k_sequence.onnx",
        "silero_vad_half.onnx",
        "silero_vad_op18_ifless.onnx",
    ]

    removed_disk: list[tuple[str, int]] = []  # (label, byte_count)

    if not lib_root.is_dir():
        print(f"  expected lib dir missing: {lib_root} — skipping strip")
    else:
        # (1) disk directories
        for relpath, label in disk_deletions:
            target = lib_root / relpath
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                size = sum(
                    f.stat().st_size for f in target.rglob("*") if f.is_file()
                )
                shutil.rmtree(target)
                removed_disk.append((label, size))
            # else: missing — skip silently

        # (1b) __pycache__/ directories: py2app compiles modules during
        #      the build and leaves the .pyc files in place. Each .pyc
        #      embeds the *build machine's* source path in its header
        #      (``/Users/<name>/.venv/lib/python3.13/...``) — that
        #      leaks the developer's home directory into every shipped
        #      bundle. The .app's embedded Python recompiles on first
        #      import with the bundle's own paths, so dropping these
        #      caches costs nothing at runtime.
        for pycache in lib_root.rglob("__pycache__"):
            if pycache.is_dir():
                size = sum(
                    f.stat().st_size for f in pycache.rglob("*") if f.is_file()
                )
                shutil.rmtree(pycache)
                removed_disk.append(
                    (f"__pycache__ ({pycache.relative_to(lib_root)})", size)
                )

        # (2) dist-info at the top level of lib/python3.13/
        for entry in list(lib_root.iterdir()):
            if entry.is_dir() and any(
                entry.name.startswith(p) for p in disk_distinfo_prefixes
            ):
                size = sum(
                    f.stat().st_size for f in entry.rglob("*") if f.is_file()
                )
                shutil.rmtree(entry)
                removed_disk.append((f"dist-info {entry.name}", size))

        # (3) silero_vad model files we don't ship. Two locations
        #     under lib_root (see silero_data_dirs above); both keep
        #     ``silero_vad.onnx`` itself, only unused variants go.
        for silero_root in silero_data_dirs:
            if not silero_root.is_dir():
                continue
            for name in silero_models_to_remove:
                f = silero_root / name
                if f.exists() and f.is_file():
                    size = f.stat().st_size
                    f.unlink()
                    removed_disk.append((f"silero_vad model {name}", size))

        # (3b) Drop top-level Resources/ duplicates of the mlx binaries
        #      that py2app's dylib dependency scan also copies out of
        #      ``lib/python3.13/mlx/lib/`` (the on-disk package copy is
        #      the one ``mlx.core`` resolves).
        resources_dir = app_dist / "Contents" / "Resources"
        for name in ("mlx.metallib", "libmlx.dylib", "libjaccl.dylib"):
            f = resources_dir / name
            if f.exists() and f.is_file():
                size = f.stat().st_size
                f.unlink()
                removed_disk.append((f"top-level {name}", size))

        # (3c) Drop Resources/include (Python C headers — only needed
        #      for compiling C extensions against the bundled Python;
        #      runtime never touches them) and Resources/openssl.ca
        #      (a CA-bundle shipped by py2app's standard recipe; the
        #      OpenSSL that ships in Frameworks/ provides its own
        #      cert store, and libssl.dylib uses the system trust store
        #      by default on macOS — verified by curl-style tests
        #      through libssl during selftest's HTTPS model download).
        resources_include = resources_dir / "include"
        if resources_include.is_dir():
            size = sum(
                f.stat().st_size for f in resources_include.rglob("*")
                if f.is_file()
            )
            shutil.rmtree(resources_include)
            removed_disk.append(("Resources/include (Python C headers)", size))

        # (3d) __pycache__/ under Contents/Resources/ (not under
        #      lib/python3.13/ — that's handled in (1b) above). These
        #      .pyc files carry the same build-machine path leak as
        #      the lib/ copies.
        for pycache in resources_dir.rglob("__pycache__"):
            if pycache.is_dir():
                size = sum(
                    f.stat().st_size for f in pycache.rglob("*") if f.is_file()
                )
                shutil.rmtree(pycache)
                removed_disk.append(
                    (f"Resources __pycache__ ({pycache.relative_to(resources_dir)})", size)
                )

        site_pyo = lib_root / "site.pyo"
        if site_pyo.is_symlink() and not site_pyo.exists():
            site_pyo.unlink()

        resources_openssl = resources_dir / "openssl.ca"
        if resources_openssl.exists() and (
            resources_openssl.is_dir() or resources_openssl.is_file()
        ):
            if resources_openssl.is_dir():
                size = sum(
                    f.stat().st_size for f in resources_openssl.rglob("*")
                    if f.is_file()
                )
                shutil.rmtree(resources_openssl)
            else:
                size = resources_openssl.stat().st_size
                resources_openssl.unlink()
            removed_disk.append(("Resources/openssl.ca (CA-bundle)", size))

        # (5) *.dSYM/ anywhere under lib/. Debug symbols are useless
        #     at runtime and add hundreds of KBs each.
        for dsym in lib_root.rglob("*.dSYM"):
            if dsym.is_dir():
                size = sum(
                    f.stat().st_size
                    for f in dsym.rglob("*")
                    if f.is_file()
                )
                shutil.rmtree(dsym)
                removed_disk.append((f"dSYM {dsym.relative_to(lib_root)}", size))

        # (5b) *.pyi stubs anywhere under lib/. These are static
        #      type-hint files consumed only by mypy / pyright; the
        #      Python interpreter never reads them. They are scattered
        #      across every wheel (numpy, huggingface_hub, etc.) and
        #      collectively add ~3 MB of dead weight.
        pyi_count = 0
        pyi_bytes = 0
        for pyi in lib_root.rglob("*.pyi"):
            if pyi.is_file():
                pyi_bytes += pyi.stat().st_size
                pyi.unlink()
                pyi_count += 1
        if pyi_count:
            removed_disk.append(
                (f"*.pyi stubs ({pyi_count} files)", pyi_bytes)
            )

        # (5c) *.bak/.orig backup files anywhere under lib/. These
        #      show up because ``_pre_patch_source_venv()`` writes
        #      ``<path>.bak`` backups of the wheel files it patches
        #      before setup() runs, and py2app then copies the entire
        #      patched package directory into the bundle. Runtime
        #      never reads them.
        bak_count = 0
        bak_bytes = 0
        for bak_glob in ("*.bak", "*.orig"):
            for bak in lib_root.rglob(bak_glob):
                if bak.is_file():
                    bak_bytes += bak.stat().st_size
                    bak.unlink()
                    bak_count += 1
        if bak_count:
            removed_disk.append(
                (f"*.bak/.orig backup files ({bak_count} files)", bak_bytes)
            )

    if removed_disk:
        total_disk = sum(sz for _, sz in removed_disk)
        print(
            f"  stripped {len(removed_disk)} on-disk tree(s); "
            f"~{total_disk / 1e6:.1f} MB freed:"
        )
        for label, size in removed_disk[:10]:
            print(f"    {label:<60}  {size / 1e6:7.2f} MB")
        if len(removed_disk) > 10:
            print(f"    ... and {len(removed_disk) - 10} more")


def main() -> None:
    if not ICNS_FILE.exists():
        sys.stderr.write(
            f"{ICNS_FILE} is missing — run `./build.sh` first, or\n"
            f"`{PROJECT_ROOT / '.venv' / 'bin' / 'python'} "
            f"{PROJECT_ROOT / 'assets' / 'icon' / 'make_icon.py'}` "
            "to generate it.\n"
        )
        sys.exit(1)

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from dictate_mac import __version__ as APP_VERSION

    OPTIONS = {
        "argv_emulation": False,
        "iconfile": str(ICNS_FILE),
        "plist": {
            "CFBundleName": "DictateMac",
            "CFBundleDisplayName": "Dictate Mac",
            "CFBundleIdentifier": "com.local.dictate-mac",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "LSMinimumSystemVersion": "11.0",
            "LSUIElement": True,
            "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription": (
                "Dictate Mac needs microphone access to recognize "
                "your speech."
            ),
            "NSAccessibilityUsageDescription": (
                "Dictate Mac synthesizes Unicode keystrokes to inject "
                "recognized text into the focused window."
            ),
            "NSHumanReadableCopyright": "© dictate-mac authors",
            "CFBundleExecutable": "DictateMac",
            "CFBundlePackageType": "APPL",
            "CFBundleSignature": "????",
        },
        "packages": [
            "dictate_mac",
            "mlx",
            "mlx_whisper",
            # GigaAM multilingual CTC backend — pure MLX, no heavy
            # transitive imports (huggingface_hub + numpy only).
            "gigaam_multilingual_mlx",
            "silero_vad",
            "silero_vad.data",
            "sounddevice",
            "rumps",
            "AppKit",
            "Foundation",
            "Quartz",
            # onnxruntime is required by the silero_vad stub. Without
            # this entry py2app misses the C extension binary in
            # python313.zip and the stub fails at first inference.
            "onnxruntime",
            "onnx_asr",
            # certifi must be an on-disk package (with cacert.pem) —
            # ssl can only load CA bundles from the filesystem. See
            # the matching zip-removal in _extract_native_runtime_libs.
            "certifi",
            # numpy is kept as a directory because the zip-import path
            # breaks its relative-import story.
            "numpy",
        ],
        "includes": [
            "numpy",
            "huggingface_hub",
            "pyobjc",
            "importlib.metadata",
            "importlib.resources",
            "importlib_resources",
            "json",
            "threading",
            "asyncio",
            "queue",
            "ctypes",
            "objc",
        ],
        # Heavy packages actually present in the build venv (silero-vad
        # pulls torch/numba/scipy transitively) that the bundle never
        # imports — the stubs break the modulegraph chain. Anything
        # not installed in the venv needs no exclude entry at all.
        "excludes": [
            "tkinter",
            "setuptools",
            "pip",
            "wheel",
            "torch",
            "numba",
            "llvmlite",
            "sympy",
            "networkx",
            "mpmath",
            "functorch",
        ],
        "strip": True,
        "optimize": 1,
        "site_packages": True,
        "use_pythonpath": False,
        "compressed": False,
        "alias": False,
    }

    # Pre-patch the source venv so py2app sees our stubs while it
    # builds the dependency graph. Without this, modulegraph reads the
    # wheel's ``mlx_whisper/timing.py`` (which has
    # ``from scipy import signal`` at module top-level) and pulls scipy
    # into the bundle before we ever replace the file. See
    # ``_pre_patch_source_venv`` for the full rationale.
    saved_venv_files = _pre_patch_source_venv()
    try:
        setup(
            app=APP,
            name="DictateMac",
            options={"py2app": OPTIONS, "build_py": {"optimize": 1}},
        )
    finally:
        # Always restore the venv — both on success and on any
        # exception during setup() — so subsequent ``uv run`` / ``make``
        # invocations see the original wheel files.
        _restore_source_venv(saved_venv_files)

    # Post-build: pull native-lib packages out of python313.zip so
    # dlopen() can find them. Done outside setup() because setup() only
    # returns after the ``run()`` finishes, and we want this on the
    # same code path that the user invokes.
    app_dist = PROJECT_ROOT / "dist" / "DictateMac.app"
    if app_dist.exists():
        _extract_native_runtime_libs(app_dist)
        _install_silero_vad_stub(app_dist)
        _install_timing_stub(app_dist)
        _strip_bundle_junk(app_dist)
        _sanitize_loose_bytecode(app_dist)
        _rewrite_boot_script(app_dist)
        _strip_info_plist_paths(app_dist)
        _assert_no_build_paths(app_dist)


if __name__ == "__main__":
    main()
