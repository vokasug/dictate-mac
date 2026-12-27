"""Regression tests for build-host path scrubbing in release artifacts."""

from __future__ import annotations

import importlib.util
import marshal
import tempfile
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_setup_module():
    spec = importlib.util.spec_from_file_location(
        "dictate_mac_build_setup",
        PROJECT_ROOT / "setup.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BuildPrivacyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.setup = _load_setup_module()

    def _make_pyc(self, source: str, filename: str) -> bytes:
        magic = importlib.util.MAGIC_NUMBER
        code = compile(source, filename, "exec")
        return magic + b"\0" * 12 + marshal.dumps(code)

    def test_pyc_constants_and_filename_are_scrubbed(self) -> None:
        home_secret = str(Path.home() / "private.txt")
        tmp_build = str(
            Path(tempfile.gettempdir()) / "dictate-build" / "cache"
        )
        project_secret = str(self.setup.PROJECT_ROOT / "private.txt")
        source = (
            f"home = {home_secret!r}\n"
            f"temporary = {tmp_build!r}\n"
            f"project = {project_secret!r}\n"
        )
        original = self._make_pyc(
            source,
            str(Path.home() / "src" / "leak.py"),
        )

        scrubbed, changed = self.setup._sanitize_pyc_bytes(original)

        self.assertTrue(changed)
        self.assertEqual(scrubbed[:16], original[:16])
        self.assertNotIn(str(Path.home()).encode(), scrubbed)
        code = marshal.loads(scrubbed[16:])
        self.assertEqual(code.co_filename, "<bytecode>/leak.py")
        namespace: dict[str, object] = {}
        exec(code, namespace)
        self.assertEqual(namespace["home"], "<home>/private.txt")
        self.assertEqual(namespace["temporary"], "<tmp>/dictate-build/cache")
        self.assertEqual(namespace["project"], "<project>/private.txt")

    def test_clean_pyc_is_returned_unchanged(self) -> None:
        original = self._make_pyc("value = 1\n", "clean.py")
        scrubbed, changed = self.setup._sanitize_pyc_bytes(original)
        self.assertFalse(changed)
        self.assertIs(scrubbed, original)

    def test_foreign_home_path_is_scrubbed_from_bytecode(self) -> None:
        original = self._make_pyc(
            'foreign = "/Users/someone/private/project"\n',
            "foreign.py",
        )
        scrubbed, changed = self.setup._sanitize_pyc_bytes(original)
        self.assertTrue(changed)
        namespace: dict[str, object] = {}
        exec(marshal.loads(scrubbed[16:]), namespace)
        self.assertEqual(namespace["foreign"], "<home>")

    def test_final_audit_inspects_plain_files_and_zip_members(self) -> None:
        marker = str(Path.home() / "private-release-file")
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Test.app"
            bundle.mkdir()

            (bundle / "leak.txt").write_text(marker)
            with self.assertRaisesRegex(RuntimeError, "leak.txt"):
                self.setup._assert_no_build_paths(bundle)
            (bundle / "leak.txt").unlink()

            archive = bundle / "python313.zip"
            with zipfile.ZipFile(
                archive, "w", zipfile.ZIP_DEFLATED
            ) as zf:
                zf.writestr("nested/data.pyc", b"prefix:" + marker.encode())
            with self.assertRaisesRegex(
                RuntimeError, "nested/data.pyc"
            ):
                self.setup._assert_no_build_paths(bundle)

            with zipfile.ZipFile(
                archive, "w", zipfile.ZIP_DEFLATED
            ) as zf:
                zf.writestr("nested/data.pyc", b"safe")
            self.setup._assert_no_build_paths(bundle)


if __name__ == "__main__":
    unittest.main()
