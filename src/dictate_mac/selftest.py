"""End-to-end self-test for dictate-mac.

Runs the headless portion of the pipeline (model load, VAD trimming, ASR
smoke, typer dispatch routing, config migration, API-ASR plumbing) and
reports each step. Designed to be runnable on any Mac without
Accessibility permission for keystroke injection, and (optionally)
without microphone access — so it can act as a smoke test after
installation or after dependency changes.

Usage::

    dictate-mac selftest [--no-mic]

Exit code is 0 if every check passed, 1 otherwise. Each check prints a
PASS/FAIL line plus a short detail string.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np

from dictate_mac.audio import SAMPLE_RATE, Recorder, trim_silence
from dictate_mac.transcriber import (
    MODEL_KIND_API,
    MODEL_KIND_GIGAAM,
    MODEL_KIND_GIGAAM_V4_E2E_RNNT,
    MODEL_KIND_LOCAL,
    MODEL_KIND_PODLODKA_FP16,
    MODEL_KIND_PODLODKA_Q8,
    _audio_to_wav_bytes,
    _transcribe_api,
    check_api_model_available,
    gigaam_loaded,
    gigaam_v4_loaded,
    model_loaded,
    transcribe,
    warm,
)
from dictate_mac.typer import type_text

logger = logging.getLogger("dictate_mac.selftest")


@dataclass(frozen=True)
class Result:
    name: str
    ok: bool
    detail: str


def _synth_silence(seconds: float = 1.0) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def _synth_speech_like(
    seconds_total: float = 2.0,
    speech_seconds: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate a speech-shaped signal: AM-modulated noise inside silence.

    silero-vad is trained on real speech, so a pure sine tone is often
    rejected. Amplitude-modulated broadband noise with a Hann envelope
    produces a signal whose energy and temporal dynamics are close enough
    to speech to trigger the VAD.
    """
    sr = SAMPLE_RATE
    n_total = int(seconds_total * sr)
    n_speech = int(speech_seconds * sr)
    rng = np.random.default_rng(seed=seed)
    noise = rng.standard_normal(n_speech).astype(np.float32)
    t = np.arange(n_speech) / sr
    am = 0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 6 * t))  # ~6 Hz syllable rate
    window = np.hanning(n_speech).astype(np.float32)
    speech = (am * window * noise * 0.5).astype(np.float32)
    audio = np.zeros(n_total, dtype=np.float32)
    start = (n_total - n_speech) // 2
    audio[start : start + n_speech] = speech
    return audio


def _check_model_load(
    name: str, model_kind: str, loaded: Callable[[], bool]
) -> Result:
    """Shared shape for every model-load check: warm, assert resident."""
    t0 = time.perf_counter()
    warm(model_kind)
    dt = time.perf_counter() - t0
    if not loaded():
        return Result(name, False, f"{model_kind} not loaded after warm()")
    return Result(name, True, f"loaded in {dt:.2f}s")


def _check_asr_smoke(name: str, model_kind: str, language: str = "auto") -> Result:
    """Shared shape for every ASR smoke check: synthetic audio in, str out.

    The recognized content is not asserted — the synthetic signal is
    not real speech; the check only proves the pipeline runs.
    """
    audio = _synth_speech_like(seconds_total=1.0, speech_seconds=0.8)
    t0 = time.perf_counter()
    text = transcribe(audio, language=language, model_kind=model_kind)
    dt = time.perf_counter() - t0
    if not isinstance(text, str):
        return Result(name, False, f"expected str, got {type(text).__name__}")
    return Result(
        name,
        True,
        f"transcribe(model_kind={model_kind!r}) returned a {len(text)}-char "
        f"string in {dt:.2f}s",
    )


def test_model_load() -> Result:
    return _check_model_load("model-load", MODEL_KIND_LOCAL, model_loaded)


def test_vad_silence() -> Result:
    audio = _synth_silence(1.0)
    out = trim_silence(audio)
    if out.size != 0:
        return Result(
            "vad-silence",
            False,
            f"expected empty output for pure-silence input, got {out.size} samples",
        )
    return Result("vad-silence", True, "trim_silence correctly returned [] for 1s of zeros")


def test_vad_speech_like() -> Result:
    """Confirm ``trim_silence`` runs cleanly on speech-shaped input.

    silero-vad is trained on real speech, so a synthetic AM-noise signal
    may or may not trigger it depending on the random seed and signal
    shape. We treat both outcomes as informative, not failing:

    * Detected within an expected window → strong PASS.
    * Rejected (empty output) → soft PASS with a note explaining why.
    * Detected but wildly off-duration → FAIL (real bug).
    """
    audio = _synth_speech_like(seconds_total=2.0, speech_seconds=1.0)
    out = trim_silence(audio)
    if out.size == 0:
        return Result(
            "vad-speech-like",
            True,
            "synthetic AM-noise not classified as speech (expected — "
            "silero-vad is tuned for real speech; mic-roundtrip covers that)",
        )
    seconds = out.size / SAMPLE_RATE
    if not (0.3 <= seconds <= 1.7):
        return Result(
            "vad-speech-like",
            False,
            f"trimmed duration {seconds:.2f}s outside expected window (0.3..1.7)",
        )
    return Result(
        "vad-speech-like",
        True,
        f"trimmed {seconds:.2f}s of synthetic speech-shaped audio",
    )


def test_asr_smoke(language: str = "auto") -> Result:
    return _check_asr_smoke("asr-smoke", MODEL_KIND_LOCAL, language)


def test_gigaam_model_load() -> Result:
    return _check_model_load("gigaam-model-load", MODEL_KIND_GIGAAM, gigaam_loaded)


def test_gigaam_asr_smoke() -> Result:
    return _check_asr_smoke("gigaam-asr-smoke", MODEL_KIND_GIGAAM)


def test_gigaam_v4_model_load() -> Result:
    return _check_model_load(
        "gigaam-v4-model-load", MODEL_KIND_GIGAAM_V4_E2E_RNNT, gigaam_v4_loaded
    )


def test_gigaam_v4_asr_smoke() -> Result:
    return _check_asr_smoke("gigaam-v4-asr-smoke", MODEL_KIND_GIGAAM_V4_E2E_RNNT)


def test_typer_dispatch() -> Result:
    """Verify the ``type_text`` router picks the requested backend.

    Patches ``dictate_mac.typer.type_text_quartz``,
    ``dictate_mac.typer.paste_text`` and
    ``dictate_mac.typer.type_text_osascript`` so no real keystrokes or
    pasteboard writes happen during the test.
    """
    import dictate_mac.typer as typer_mod

    calls: list[tuple[str, tuple, dict]] = []
    real_q = typer_mod.type_text_quartz
    real_p = typer_mod.paste_text
    real_a = typer_mod.type_text_osascript
    typer_mod.type_text_quartz = lambda *a, **kw: calls.append(("quartz", a, kw))
    typer_mod.paste_text = lambda *a, **kw: calls.append(("paste", a, kw))
    typer_mod.type_text_osascript = lambda *a, **kw: calls.append(("osascript", a, kw))
    try:
        type_text("hello", backend="quartz")
        type_text("instant", backend="paste")
        type_text("world", backend="osascript")
        type_text("default")  # default backend must be quartz
    finally:
        typer_mod.type_text_quartz = real_q
        typer_mod.paste_text = real_p
        typer_mod.type_text_osascript = real_a

    expected = [
        ("quartz", ("hello",), {"per_char_delay_ms": 8}),
        ("paste", ("instant",), {"restore_clipboard": True}),
        ("osascript", ("world",), {}),
        ("quartz", ("default",), {"per_char_delay_ms": 8}),
    ]
    if calls != expected:
        return Result(
            "typer-dispatch",
            False,
            f"unexpected dispatch log: {calls!r} (expected {expected!r})",
        )
    return Result(
        "typer-dispatch",
        True,
        "router dispatched quartz/paste/osascript/default correctly without injecting keystrokes",
    )


def test_paste_clipboard_roundtrip() -> Result:
    """Verify the full pasteboard snapshot/restore used by paste_text.

    Uses a unique pasteboard, leaving the general clipboard untouched.
    No Cmd+V is posted. Best-effort: if the pasteboard is unavailable
    (headless SSH session without a window server), the check soft-passes.
    """
    try:
        from AppKit import (
            NSPasteboard,
            NSPasteboardItem,
            NSPasteboardTypePNG,
            NSPasteboardTypeString,
        )
        from Foundation import NSData

        from dictate_mac.typer import _snapshot_pasteboard

        pb = NSPasteboard.pasteboardWithUniqueName()
        png_payload = b"\x89PNG\r\n\x1a\ndictate-mac selftest"
        png_data = NSData.dataWithBytes_length_(png_payload, len(png_payload))

        image_item = NSPasteboardItem.alloc().init()
        image_item.setData_forType_(png_data, NSPasteboardTypePNG)
        text_item = NSPasteboardItem.alloc().init()
        text_item.setString_forType_("original text", NSPasteboardTypeString)
        pb.writeObjects_([image_item, text_item])
        old = _snapshot_pasteboard(pb)

        probe = "dictate-mac selftest probe"
        pb.clearContents()
        pb.setString_forType_(probe, NSPasteboardTypeString)
        read_back = pb.stringForType_(NSPasteboardTypeString)

        pb.clearContents()
        pb.writeObjects_(old)
        restored = pb.pasteboardItems() or []

        if read_back is None or str(read_back) != probe:
            return Result(
                "paste-clipboard-roundtrip",
                False,
                f"pasteboard read-back mismatch: {read_back!r}",
            )
        if len(restored) != 2:
            return Result(
                "paste-clipboard-roundtrip",
                False,
                f"expected 2 restored items, got {len(restored)}",
            )
        restored_png = restored[0].dataForType_(NSPasteboardTypePNG)
        restored_text = restored[1].stringForType_(NSPasteboardTypeString)
        if (
            restored_png is None
            or not restored_png.isEqualToData_(png_data)
            or restored_text is None
            or str(restored_text) != "original text"
        ):
            return Result(
                "paste-clipboard-roundtrip",
                False,
                "image or text data mismatch after pasteboard restore",
            )
        return Result(
            "paste-clipboard-roundtrip",
            True,
            "text, image data, and multiple items survive snapshot/restore",
        )
    except Exception as exc:  # noqa: BLE001
        return Result(
            "paste-clipboard-roundtrip",
            True,
            f"pasteboard unavailable in this session ({exc}); skipping",
        )


def test_mic_roundtrip(seconds: float = 1.5, language: str = "auto") -> Result:
    """Record from the default microphone, run through VAD + ASR.

    Best-effort: returns PASS with a note if the room was silent (VAD
    returns empty). Only fails if the recorder itself errors out.
    """
    try:
        rec = Recorder()
        rec.start()
        time.sleep(seconds)
        audio = rec.stop()
    except Exception as exc:  # noqa: BLE001
        return Result(
            "mic-roundtrip",
            False,
            f"recorder failed: {exc} (check Microphone permission for Terminal)",
        )
    if audio.size == 0:
        return Result("mic-roundtrip", False, "recorder returned empty buffer")
    trimmed = trim_silence(audio)
    if trimmed.size == 0:
        return Result(
            "mic-roundtrip",
            True,
            f"recorded {audio.size / SAMPLE_RATE:.2f}s but VAD found no speech "
            "(silent room? speak during recording for a real test)",
        )
    t0 = time.perf_counter()
    text = transcribe(trimmed, language=language)
    dt = time.perf_counter() - t0
    return Result(
        "mic-roundtrip",
        True,
        f"recorded {audio.size / SAMPLE_RATE:.2f}s -> VAD "
        f"{trimmed.size / SAMPLE_RATE:.2f}s -> ASR {len(text)} chars in {dt:.2f}s "
        f"(language={language!r})",
    )


def test_ssl_certifi_on_disk() -> Result:
    """certifi's CA bundle must be a real file on the filesystem.

    ``ssl.create_default_context(cafile=certifi.where())`` — used by
    httpx (huggingface_hub model download) and requests (API backend)
    — can only read from disk. In a py2app bundle where certifi lives
    inside python313.zip, ``certifi.where()`` returns a non-existent
    path and every HTTPS call dies with ``FileNotFoundError``. This
    check catches that packaging regression.
    """
    import os
    import ssl

    import certifi

    for var in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        val = os.environ.get(var)
        if val and not Path(val).exists():
            return Result(
                "ssl-certifi",
                False,
                f"{var}={val!r} points at a non-existent path "
                "(httpx trust_env would fail every HTTPS call)",
            )

    pem = certifi.where()
    if not pem or not Path(pem).is_file():
        return Result(
            "ssl-certifi",
            False,
            f"certifi.where() -> {pem!r} is not a real file on disk "
            "(HTTPS would fail with FileNotFoundError)",
        )
    try:
        ssl.create_default_context(cafile=pem)
    except Exception as exc:  # noqa: BLE001
        return Result(
            "ssl-certifi",
            False,
            f"ssl.create_default_context(cafile={pem!r}) raised: {exc}",
        )
    try:
        import httpx

        httpx.Client()
    except Exception as exc:  # noqa: BLE001
        return Result(
            "ssl-certifi",
            False,
            f"httpx.Client() (trust_env path used by huggingface_hub) "
            f"raised: {exc}",
        )
    return Result("ssl-certifi", True, f"CA bundle readable at {pem}")


def test_config_v1_migration_keeps_language() -> Result:
    """A v1 config.json (no model_kind) loads as model_kind='local' with
    empty API fields and the persisted language preserved."""
    from dictate_mac import config as config_mod

    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "config.json"
        target.write_text(json.dumps({"_v": 1, "language": "ru"}))

        original = config_mod.config_path
        try:
            config_mod.config_path = lambda: target
            loaded = config_mod.load()
        finally:
            config_mod.config_path = original

        if loaded.language != "ru":
            return Result(
                "config-v1-migration",
                False,
                f"language lost: {loaded.language!r} (expected 'ru')",
            )
        if loaded.model_kind != config_mod.MODEL_KIND_LOCAL:
            return Result(
                "config-v1-migration",
                False,
                f"model_kind wrong: {loaded.model_kind!r}",
            )
        if loaded.api_endpoint or loaded.api_key or loaded.api_model_id:
            return Result(
                "config-v1-migration",
                False,
                "v1 file unexpectedly produced non-empty API fields",
            )

        on_disk_after = json.loads(target.read_text())
        if on_disk_after.get("_v") != 1:
            return Result(
                "config-v1-migration",
                False,
                f"v1 file was rewritten on load: {on_disk_after}",
            )

        return Result(
            "config-v1-migration",
            True,
            "v1 schema accepted, language preserved, model_kind defaulted to 'local'",
        )


def test_config_invalid_endpoint_rejected() -> Result:
    """PersistedSettings with model_kind='api' and a non-http endpoint
    is rejected by ``is_valid``."""
    from dictate_mac.config import PersistedSettings

    invalid_endpoints = [
        "",
        "ftp://example.test/v1",
        "example.test/v1",
        "htp:/typo.example/v1",
    ]
    for endpoint in invalid_endpoints:
        s = PersistedSettings(
            model_kind=MODEL_KIND_API,
            api_endpoint=endpoint,
            api_key="k",
            api_model_id="m",
        )
        if s.is_valid():
            return Result(
                "config-invalid-endpoint",
                False,
                f"endpoint {endpoint!r} should be rejected",
            )
    return Result(
        "config-invalid-endpoint",
        True,
        f"rejected {len(invalid_endpoints)} malformed endpoints",
    )


def test_config_v3_kind_migrates_to_v4() -> Result:
    """A persisted v3 ONNX selection loads as the replacement v4 kind."""
    from dictate_mac import config as config_mod

    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "config.json"
        target.write_text(
            json.dumps(
                {
                    "_v": 2,
                    "language": "ru",
                    "model_kind": "gigaam_v3_e2e_rnnt",
                }
            )
        )
        original = config_mod.config_path
        try:
            config_mod.config_path = lambda: target
            loaded = config_mod.load()
        finally:
            config_mod.config_path = original

        if loaded.model_kind != config_mod.MODEL_KIND_GIGAAM_V4_E2E_RNNT:
            return Result(
                "config-v3-kind-migration",
                False,
                f"legacy kind resolved to {loaded.model_kind!r}",
            )
        if loaded.language != "ru":
            return Result(
                "config-v3-kind-migration",
                False,
                f"language lost: {loaded.language!r}",
            )
        on_disk = json.loads(target.read_text())
        if on_disk.get("model_kind") != "gigaam_v3_e2e_rnnt":
            return Result(
                "config-v3-kind-migration",
                False,
                "load() rewrote the file instead of leaving it for the next save",
            )

    return Result(
        "config-v3-kind-migration",
        True,
        "gigaam_v3_e2e_rnnt loads as gigaam_v4_e2e_rnnt; language preserved",
    )


def test_config_missing_api_fields_when_kind_local() -> Result:
    """PersistedSettings with model_kind='local' accepts empty
    api_* fields; the same payload with model_kind='api' is rejected."""
    from dictate_mac.config import PersistedSettings

    local_only = PersistedSettings(model_kind="local")
    if not local_only.is_valid():
        return Result(
            "config-api-required-when-api",
            False,
            "local model_kind with empty API fields should be valid",
        )

    api_partial = PersistedSettings(
        model_kind=MODEL_KIND_API, api_endpoint="http://x/v1",
    )
    if api_partial.is_valid():
        return Result(
            "config-api-required-when-api",
            False,
            "api model_kind missing key + model_id should be invalid",
        )

    return Result(
        "config-api-required-when-api",
        True,
        "local kind accepts empty API fields; api kind rejects partial fields",
    )


def test_config_local_kinds_valid() -> Result:
    """Every local (non-API) kind is first-class: accepted by is_valid
    with empty API fields and preserved by a save/load roundtrip."""
    from dictate_mac import config as config_mod
    from dictate_mac.config import PersistedSettings

    kinds = (
        config_mod.MODEL_KIND_GIGAAM,
        config_mod.MODEL_KIND_GIGAAM_V4_E2E_RNNT,
        config_mod.MODEL_KIND_PODLODKA_FP16,
        config_mod.MODEL_KIND_PODLODKA_Q8,
    )
    for kind in kinds:
        if kind not in config_mod.MODEL_KINDS:
            return Result(
                "config-local-kinds", False, f"{kind!r} missing from MODEL_KINDS"
            )
        if not PersistedSettings(model_kind=kind, language="ru").is_valid():
            return Result(
                "config-local-kinds",
                False,
                f"{kind!r} with empty API fields should be valid",
            )

    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "config.json"
        original = config_mod.config_path
        try:
            config_mod.config_path = lambda: target
            for kind in kinds:
                config_mod.save(PersistedSettings(model_kind=kind, language="ru"))
                loaded = config_mod.load()
                if loaded.model_kind != kind or loaded.language != "ru":
                    return Result(
                        "config-local-kinds",
                        False,
                        f"roundtrip for {kind!r} lost fields: {loaded!r}",
                    )
        finally:
            config_mod.config_path = original
    return Result(
        "config-local-kinds",
        True,
        "gigaam/gigaam_v4_e2e_rnnt/podlodka_fp16/podlodka_q8 valid "
        "without API fields; roundtrip preserves them",
    )


def test_audio_to_wav_bytes_round_trip() -> Result:
    """numpy -> int16 WAV bytes -> numpy: amplitude preserved within
    one quantization step."""
    import io
    import wave

    duration = 0.5
    sr = SAMPLE_RATE
    t = np.arange(int(duration * sr)) / sr
    audio = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wav = _audio_to_wav_bytes(audio, sr)

    if wav[:4] != b"RIFF":
        return Result(
            "audio-wav-roundtrip",
            False,
            f"unexpected wav header: {wav[:4]!r}",
        )

    with wave.open(io.BytesIO(wav), "rb") as r:
        if r.getnchannels() != 1:
            return Result(
                "audio-wav-roundtrip",
                False,
                f"channels={r.getnchannels()} (expected 1)",
            )
        if r.getframerate() != sr:
            return Result(
                "audio-wav-roundtrip",
                False,
                f"sample rate={r.getframerate()} (expected {sr})",
            )
        if r.getsampwidth() != 2:
            return Result(
                "audio-wav-roundtrip",
                False,
                f"sample width={r.getsampwidth()} (expected 2)",
            )
        decoded = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16)

    expected = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
    diff = int(np.abs(decoded.astype(np.int32) - expected.astype(np.int32)).max())
    if diff > 1:
        return Result(
            "audio-wav-roundtrip",
            False,
            f"amplitude drift {diff} LSB exceeds 1-sample tolerance",
        )

    empty_wav = _audio_to_wav_bytes(np.zeros(0, dtype=np.float32), sr)
    if len(empty_wav) < 44:
        return Result(
            "audio-wav-roundtrip",
            False,
            f"empty audio produced {len(empty_wav)} bytes (need header)",
        )

    return Result(
        "audio-wav-roundtrip",
        True,
        f"{audio.size} samples encoded and decoded, max drift {diff} LSB",
    )


def test_last_recording_wav_saved() -> Result:
    """``state._save_last_recording`` writes the trimmed buffer as a
    valid 16 kHz mono 16-bit WAV next to the log file (path patched
    to a temp dir so the user's real last recording is untouched)."""
    import tempfile
    import wave
    from pathlib import Path
    from unittest import mock

    from dictate_mac import state as state_mod

    duration = 0.5
    sr = SAMPLE_RATE
    t = np.arange(int(duration * sr)) / sr
    audio = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "sub" / "last-recording.wav"
        with mock.patch.object(state_mod, "LAST_RECORDING_WAV", wav_path):
            state_mod._save_last_recording(audio)

        if not wav_path.exists():
            return Result(
                "last-recording-wav",
                False,
                f"{wav_path} was not written",
            )
        with wave.open(str(wav_path), "rb") as r:
            params = (r.getnchannels(), r.getsampwidth(), r.getframerate())
            frames = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16)

    if params != (1, 2, sr):
        return Result(
            "last-recording-wav",
            False,
            f"wav params {params} (expected (1, 2, {sr}))",
        )
    if frames.size != audio.size:
        return Result(
            "last-recording-wav",
            False,
            f"{frames.size} samples in wav (expected {audio.size})",
        )
    return Result(
        "last-recording-wav",
        True,
        f"parent dir created, {frames.size} samples at 16 kHz mono int16",
    )


def test_api_transcribe_sends_model_id_and_bearer() -> Result:
    """Mock ``requests.post`` and confirm the ASR builder sends the
    correct URL, multipart `model` field and `Authorization` header."""
    import dictate_mac.transcriber as t

    captured: dict = {}

    class _FakeResp:
        status_code = 200
        ok = True
        text = ""

        def json(self) -> dict:
            return {"text": "  hello world  "}

    def fake_post(url, *, files, data, headers, timeout):
        captured["url"] = url
        captured["files"] = files
        captured["data"] = data
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _FakeResp()

    class _FakeRequests:
        def post(self, url, *, files, data, headers, timeout):
            return fake_post(url, files=files, data=data, headers=headers, timeout=timeout)

    real = t.requests
    try:
        t.requests = _FakeRequests()
        audio = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
        text = t.transcribe(
            audio,
            language="en",
            model_kind=t.MODEL_KIND_API,
            api_endpoint="http://example.test/v1/",
            api_key="TESTKEY",
            api_model_id="test-model",
        )
    finally:
        t.requests = real

    if text != "hello world":
        return Result(
            "api-transcribe-headers",
            False,
            f"unexpected text: {text!r}",
        )
    if captured.get("url") != "http://example.test/v1/audio/transcriptions":
        return Result(
            "api-transcribe-headers",
            False,
            f"unexpected url: {captured.get('url')!r}",
        )
    if captured.get("data", {}).get("model") != "test-model":
        return Result(
            "api-transcribe-headers",
            False,
            f"multipart model wrong: {captured.get('data', {}).get('model')!r}",
        )
    if captured.get("data", {}).get("language") != "en":
        return Result(
            "api-transcribe-headers",
            False,
            f"language field wrong: {captured.get('data', {}).get('language')!r} "
            "(expected 'en' to be forwarded to the gateway)",
        )
    if captured.get("headers", {}).get("Authorization") != "Bearer TESTKEY":
        return Result(
            "api-transcribe-headers",
            False,
            f"Authorization header wrong: "
            f"{captured.get('headers', {}).get('Authorization')!r}",
        )
    file_payload = captured.get("files", {})
    file_name = file_payload.get("file", (None, None, None))[0]
    if file_name != "audio.wav":
        return Result(
            "api-transcribe-headers",
            False,
            f"file name wrong: {file_name!r}",
        )

    return Result(
        "api-transcribe-headers",
        True,
        "POST url+model+bearer+filename+language all wired correctly",
    )


def test_api_transcribe_omits_language_when_auto() -> Result:
    """When ``language='auto'`` (the sentinel), the multipart body
    must NOT carry a ``language`` field — the gateway should fall
    back to its own language detection."""
    import dictate_mac.transcriber as t

    captured: dict = {}

    class _FakeResp:
        status_code = 200
        ok = True
        text = ""

        def json(self) -> dict:
            return {"text": "hi"}

    class _FakeRequests:
        def post(self, url, *, files, data, headers, timeout):
            captured["data"] = data
            return _FakeResp()

    real = t.requests
    try:
        t.requests = _FakeRequests()
        t.transcribe(
            np.zeros(SAMPLE_RATE // 4, dtype=np.float32),
            language="auto",
            model_kind=t.MODEL_KIND_API,
            api_endpoint="http://example.test/v1",
            api_key="k",
            api_model_id="m",
        )
    finally:
        t.requests = real

    if "language" in captured.get("data", {}):
        return Result(
            "api-transcribe-auto-language",
            False,
            f"'language' field should be absent in auto mode, "
            f"got {captured['data'].get('language')!r}",
        )
    return Result(
        "api-transcribe-auto-language",
        True,
        "'language' field omitted from form when language='auto'",
    )


def test_models_endpoint_check_accepts_and_rejects() -> Result:
    """Mock ``GET /models`` with several response shapes and confirm
    the validator categorises each correctly. Secret strings must
    never appear in the raised errors."""
    import dictate_mac.transcriber as t

    case_results: list[tuple[str, bool, str | None]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict | None = None,
                     text: str = "") -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = text
            self.ok = 200 <= status_code < 300

        def json(self) -> dict:
            assert self._payload is not None
            return self._payload

    def run_case(name: str, status: int, payload: dict | None,
                 expect_ok: bool, must_not_contain: str | None = None) -> None:
        captured: dict = {}

        class _FakeReq:
            def get(self, url, *, headers, timeout):
                captured["url"] = url
                captured["headers"] = headers
                captured["timeout"] = timeout
                return _FakeResp(status, payload)

        real = t.requests
        try:
            t.requests = _FakeReq()
            try:
                check_api_model_available(
                    "http://example.test/v1",
                    "SECRET_KEY_DO_NOT_LEAK",
                    "wanted-model",
                    timeout=5.0,
                )
                outcome_ok = True
                detail = None
            except RuntimeError as exc:
                outcome_ok = False
                detail = str(exc)
        finally:
            t.requests = real

        if expect_ok != outcome_ok:
            case_results.append((name, False, f"expected ok={expect_ok} got {outcome_ok} ({detail})"))
            return
        if must_not_contain is not None and detail is not None and must_not_contain in detail:
            case_results.append((name, False, f"error leaked secret: {detail!r}"))
            return
        case_results.append((name, True, None))

    run_case(
        "200 with model",
        200,
        {"data": [{"id": "wanted-model"}, {"id": "other"}]},
        expect_ok=True,
    )
    run_case(
        "200 missing model",
        200,
        {"data": [{"id": "different-model"}]},
        expect_ok=False,
        must_not_contain="SECRET_KEY_DO_NOT_LEAK",
    )
    run_case(
        "401",
        401,
        None,
        expect_ok=False,
        must_not_contain="SECRET_KEY_DO_NOT_LEAK",
    )
    run_case(
        "404",
        404,
        None,
        expect_ok=False,
        must_not_contain="SECRET_KEY_DO_NOT_LEAK",
    )
    run_case(
        "500",
        500,
        None,
        expect_ok=False,
        must_not_contain="SECRET_KEY_DO_NOT_LEAK",
    )

    failures = [r for r in case_results if not r[1]]
    if failures:
        msg = "; ".join(f"{n}: {d}" for n, _, d in failures)
        return Result(
            "api-models-check",
            False,
            f"{len(failures)} case(s) failed: {msg}",
        )
    return Result(
        "api-models-check",
        True,
        f"{len(case_results)} cases (200/id, 200/missing, 401, 404, 500) handled correctly",
    )


def test_gigaam_dispatch() -> Result:
    """transcribe(model_kind='gigaam') routes to the GigaAM path and
    ignores the language argument; whisper/api routing is untouched."""
    import dictate_mac.transcriber as t

    calls: dict = {}

    def fake_gigaam(audio: np.ndarray) -> str:
        calls["gigaam"] = audio.size
        return "gigaam-text"

    def fake_local(
        audio: np.ndarray, language: str, model_kind: str = "local"
    ) -> str:
        calls["local"] = language
        calls["local_kind"] = model_kind
        return "local-text"

    real_gigaam, real_local = t._transcribe_gigaam, t._transcribe_local
    try:
        t._transcribe_gigaam = fake_gigaam
        t._transcribe_local = fake_local
        audio = _synth_speech_like(seconds_total=1.0, speech_seconds=0.5)

        out = t.transcribe(audio, language="ru", model_kind=t.MODEL_KIND_GIGAAM)
        if out != "gigaam-text" or calls.get("gigaam") != audio.size:
            return Result(
                "gigaam-dispatch",
                False,
                f"gigaam path not hit: out={out!r} calls={calls}",
            )
        if "local" in calls:
            return Result(
                "gigaam-dispatch",
                False,
                "whisper path was invoked for model_kind='gigaam'",
            )

        calls.clear()
        out = t.transcribe(audio, language="ru")
        if out != "local-text" or calls.get("local") != "ru":
            return Result(
                "gigaam-dispatch",
                False,
                f"default whisper routing broken: out={out!r} calls={calls}",
            )
    finally:
        t._transcribe_gigaam, t._transcribe_local = real_gigaam, real_local

    return Result(
        "gigaam-dispatch",
        True,
        "model_kind='gigaam' routes to GigaAM; default still routes to whisper",
    )


def test_gigaam_v4_dispatch() -> Result:
    import dictate_mac.transcriber as t

    calls: dict = {}

    def fake_v4(audio: np.ndarray) -> str:
        calls["v4"] = audio.size
        return "v4-text"

    def fake_local(audio: np.ndarray, language: str, model_kind: str) -> str:
        calls["local"] = model_kind
        return "local-text"

    real_v4, real_local = t._transcribe_gigaam_v4, t._transcribe_local
    try:
        t._transcribe_gigaam_v4 = fake_v4
        t._transcribe_local = fake_local
        audio = _synth_speech_like(seconds_total=1.0, speech_seconds=0.5)
        out = t.transcribe(
            audio, language="ru", model_kind=t.MODEL_KIND_GIGAAM_V4_E2E_RNNT
        )
    finally:
        t._transcribe_gigaam_v4, t._transcribe_local = real_v4, real_local

    if out != "v4-text" or calls.get("v4") != audio.size or "local" in calls:
        return Result(
            "gigaam-v4-dispatch",
            False,
            f"routing wrong: out={out!r} calls={calls}",
        )
    return Result(
        "gigaam-v4-dispatch", True, "RNNT kind bypasses the Whisper and CTC paths"
    )


def test_gigaam_v4_load_contract() -> Result:
    from unittest import mock

    import onnx_asr

    import dictate_mac.transcriber as t

    asr = mock.Mock()
    timestamped = mock.Mock()
    asr.with_timestamps.return_value = timestamped
    with (
        mock.patch.object(t, "_gigaam_v4_model", None),
        mock.patch.object(t, "_gigaam_v4_model_cached", return_value=True),
        mock.patch(
            "huggingface_hub.snapshot_download", return_value="/pinned-asr"
        ) as snapshot_download,
        mock.patch.object(onnx_asr, "load_model", return_value=asr) as load_model,
    ):
        loaded = t._load_gigaam_v4()

    if loaded is not timestamped:
        return Result(
            "gigaam-v4-load-contract", False, "timestamp adapter was not returned"
        )
    snapshot_download.assert_called_once_with(
        repo_id=t.GIGAAM_V4_REPO,
        revision=t.GIGAAM_V4_REVISION,
        allow_patterns=list(t.GIGAAM_V4_FILES),
        local_files_only=True,
    )
    load_model.assert_called_once_with(
        "gigaam-v4-e2e-rnnt",
        "/pinned-asr",
        quantization="int8",
        providers=["CPUExecutionProvider"],
        sess_options=mock.ANY,
    )
    # The arena keeps the peak activation memory of the largest dictation
    # alive until the session is destroyed, so it must stay off.
    if load_model.call_args.kwargs["sess_options"].enable_cpu_mem_arena:
        return Result("gigaam-v4-load-contract", False, "CPU memory arena left enabled")
    asr.with_timestamps.assert_called_once_with()
    return Result(
        "gigaam-v4-load-contract",
        True,
        "pinned v4 E2E RNNT INT8 with token timestamps; CPU arena off",
    )


def test_cache_ref_contract() -> Result:
    """Pinned snapshots get the app's ref so `hf cache prune` keeps them.

    `huggingface_hub` writes a ref only for branch/tag revisions; the app
    pins commits, so without this ref `hf cache prune` deletes the model.
    The ref must be one per repository (moved to the current commit, not
    accumulated) and must be written by the download path itself.
    """
    from unittest import mock

    import dictate_mac.transcriber as t

    commit1 = "5245d60b52d4ae73d84b504920aa4fd8fae20ecd"
    commit2 = "0123456789abcdef0123456789abcdef01234567"
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "models--example--pinned"
        snap1 = repo / "snapshots" / commit1
        (snap1 / "q8").mkdir(parents=True)
        (snap1 / "q8" / "weights.safetensors").write_bytes(b"weights")

        t._record_cache_ref(snap1)
        ref = repo / "refs" / t.CACHE_REF
        if not ref.is_file() or ref.read_text().strip() != commit1:
            return Result(
                "cache-ref-contract", False, f"ref not written: {ref}"
            )

        snap2 = repo / "snapshots" / commit2
        snap2.mkdir()
        t._record_cache_ref(snap2)
        if ref.read_text().strip() != commit2:
            return Result(
                "cache-ref-contract", False, "ref did not move to the new commit"
            )
        stale = [
            p.name
            for p in ref.parent.iterdir()
            if p.name != t.CACHE_REF
        ]
        if stale:
            return Result(
                "cache-ref-contract",
                False,
                f"stale refs accumulated: {stale}",
            )

        # The download path (not only the helper) must record the ref.
        with (
            mock.patch.object(t, "_local_path_cache", None),
            mock.patch(
                "huggingface_hub.snapshot_download", return_value=str(snap1)
            ),
        ):
            got = t._local_model_path(t.MODEL_KIND_LOCAL)
        if Path(got) != snap1:
            return Result(
                "cache-ref-contract", False, f"download path returned {got!r}"
            )
        if ref.read_text().strip() != commit1:
            return Result(
                "cache-ref-contract",
                False,
                "download path did not record the ref",
            )

        # The GigaAM package loader can download on its own (warmup and
        # selftest bypass _download_gigaam); the load path must pin that
        # snapshot too.
        gigaam_snap = (
            Path(tmp)
            / "models--ai-babai--gigaam-multilingual-mlx"
            / "snapshots"
            / "1fe72b9ab529ed6d214d325f6f680dea08958c32"
        )
        gigaam_snap.mkdir(parents=True)
        with mock.patch(
            "huggingface_hub.snapshot_download", return_value=str(gigaam_snap)
        ):
            t._pin_cached_gigaam()
        gigaam_ref = gigaam_snap.parent.parent / "refs" / t.CACHE_REF
        if (
            not gigaam_ref.is_file()
            or gigaam_ref.read_text().strip() != gigaam_snap.name
        ):
            return Result(
                "cache-ref-contract",
                False,
                "cached GigaAM snapshot was not pinned",
            )
    return Result(
        "cache-ref-contract",
        True,
        "one ref per repo, moved on revision change, recorded by downloads",
    )


def test_gigaam_v4_window_stitching() -> Result:
    from types import SimpleNamespace
    from unittest import mock

    import dictate_mac.transcriber as t

    def result(tokens, offset: float = 0.0):
        starts = [start for _, start, _ in tokens]
        ends = [end for _, _, end in tokens]
        return SimpleNamespace(
            tokens=[text for text, _, _ in tokens],
            timestamps=[start - offset for start in starts],
            end_timestamps=[end - offset for end in ends],
            text="".join(text for text, _, _ in tokens),
        )

    first = result(
        [
            (" Привет", 1.0, 1.5),
            (",", 1.6, 1.7),
            (" мир", 2.0, 2.5),
            (".", 2.6, 2.7),
            (" Общая", 19.0, 19.5),
            (" конец", 21.0, 21.5),
            (".", 21.6, 21.7),
        ]
    )
    middle = result(
        [
            (" мир", 16.0, 16.5),
            (".", 16.6, 16.7),
            (" Общая", 19.0, 19.5),
            (" конец", 21.0, 21.5),
            (".", 21.6, 21.7),
            (" Вторая", 38.0, 38.5),
            (".", 38.6, 38.7),
            (" фраза", 41.0, 41.5),
        ],
        offset=15.0,
    )
    last = result(
        [
            (" Вторая", 38.0, 38.5),
            (".", 38.6, 38.7),
            (" фраза", 41.0, 41.5),
            (".", 41.6, 41.7),
        ],
        offset=35.0,
    )

    class FakeAdapter:
        def recognize(self, audio: np.ndarray, *, sample_rate: int):
            return {
                25 * SAMPLE_RATE: first,
                30 * SAMPLE_RATE: middle,
                10 * SAMPLE_RATE: last,
            }[audio.size]

    with mock.patch.object(t, "_load_gigaam_v4", return_value=FakeAdapter()):
        audio = np.zeros(45 * SAMPLE_RATE, dtype=np.float32)
        out = t._transcribe_gigaam_v4(audio)

    if out != "Привет, мир. Общая конец. Вторая. Фраза.":
        return Result(
            "gigaam-v4-window-stitching",
            False,
            f"stitched output wrong: {out!r}",
        )
    return Result(
        "gigaam-v4-window-stitching",
        True,
        "45 s buffer decoded in 25/30/10 s windows; overlaps deduplicated "
        "and the post-sentence seam is capitalised",
    )


def test_whisper_decode_options() -> Result:
    """The whisper path pins its decode options: coptt=True for style
    continuity, a trimmed (0.0, 0.2, 0.4) fallback ladder, best_of=3,
    and a style prompt for the 30 mapped languages only."""
    import dictate_mac.transcriber as t

    captured: dict = {}

    def fake_transcribe(audio, **kwargs):
        captured.update(kwargs)
        return {"text": "ok", "segments": []}

    real_mlx = None
    try:
        import mlx_whisper

        real_mlx = mlx_whisper.transcribe
        mlx_whisper.transcribe = fake_transcribe

        audio = _synth_speech_like(seconds_total=1.0, speech_seconds=0.5)
        cases = (
            ("ru", True), ("en", True), ("zh", True), ("de", True),
            ("auto", False), ("is", False),  # "is" is outside the top-30 map
        )
        for language, expect_prompt in cases:
            captured.clear()
            t._transcribe_local_mlx(audio, language)
            if captured.get("condition_on_previous_text") is not True:
                return Result(
                    "whisper-decode-options",
                    False,
                    f"language={language}: condition_on_previous_text="
                    f"{captured.get('condition_on_previous_text')!r} (expected True)",
                )
            if tuple(captured.get("temperature") or ()) != (0.0, 0.2, 0.4):
                return Result(
                    "whisper-decode-options",
                    False,
                    f"language={language}: temperature="
                    f"{captured.get('temperature')!r} (expected (0.0, 0.2, 0.4))",
                )
            if captured.get("best_of") != 3:
                return Result(
                    "whisper-decode-options",
                    False,
                    f"language={language}: best_of={captured.get('best_of')!r} (expected 3)",
                )
            prompt = captured.get("initial_prompt")
            if expect_prompt and not prompt:
                return Result(
                    "whisper-decode-options",
                    False,
                    f"language={language}: expected a style prompt, got {prompt!r}",
                )
            if not expect_prompt and prompt is not None:
                return Result(
                    "whisper-decode-options",
                    False,
                    f"language={language}: expected no prompt, got {prompt!r}",
                )
    finally:
        if real_mlx is not None:
            import mlx_whisper

            mlx_whisper.transcribe = real_mlx

    return Result(
        "whisper-decode-options",
        True,
        "coptt=True + ladder (0.0,0.2,0.4) + best_of=3; style prompt "
        "for the 30 mapped languages only",
    )


def test_gigaam_chunking() -> Result:
    """A >20 s buffer is decoded in 20 s/2 s-overlap windows; words in
    overlap regions are kept only in the window holding their midpoint."""
    import mlx.core as mx

    import dictate_mac.transcriber as t

    class _Config:
        vocabulary = [" ", "a", "b"]

    class _FakeGigaam:
        def __init__(self) -> None:
            self.config = _Config()
            self.calls: list[tuple[int, int]] = []  # (ndim, samples)

        def __call__(self, audio, lengths=None):
            self.calls.append((audio.ndim, int(audio.shape[-1])))
            enc = int(audio.shape[-1]) // 640  # 16k / (hop 160 * subs 4)
            return (
                mx.zeros((1, enc, 3), dtype=mx.float32),
                mx.array([enc], dtype=mx.int32),
            )

        def greedy_decode(self, logits, lengths):
            # word "b" at frame 5 (mid ~0.2 s — inside the overlap,
            # kept only by the first window), word "a" at frame 100
            # (mid ~4 s — kept by every window).
            return [{"text": "b a", "token_ids": [2, 0, 1], "token_frames": [5, 50, 100]}]

    fake = _FakeGigaam()
    real_load = t._load_gigaam
    try:
        t._load_gigaam = lambda: fake
        sr = 16000
        out = t._transcribe_gigaam(np.zeros(45 * sr, dtype=np.float32))
        # 45 s → windows [0,20), [18,38), [36,45) — 3 calls.
        sizes = [n for _, n in fake.calls]
        if sizes != [20 * sr, 20 * sr, 9 * sr]:
            return Result(
                "gigaam-chunking",
                False,
                f"unexpected window sizes: {sizes} (expected [320000, 320000, 144000])",
            )
        if out != "b a a a":
            return Result(
                "gigaam-chunking",
                False,
                f"stitch wrong: {out!r} (expected 'b a a a' — overlap word "
                "'b' kept only once)",
            )
        if any(ndim != 2 for ndim, _ in fake.calls):
            return Result(
                "gigaam-chunking",
                False,
                "chunk windows must be decoded as batched (1, N) input",
            )

        fake.calls.clear()
        out = t._transcribe_gigaam(np.zeros(5 * sr, dtype=np.float32))
        sizes = [n for _, n in fake.calls]
        if sizes != [5 * sr] or out != "b a":
            return Result(
                "gigaam-chunking",
                False,
                f"short buffer must stay one-shot: calls={sizes} out={out!r}",
            )
    finally:
        t._load_gigaam = real_load

    return Result(
        "gigaam-chunking",
        True,
        "45 s → 3 windows [20 s + 2 s overlap]; midpoint stitch dedupes "
        "overlap words; 5 s stays one-shot",
    )


def test_podlodka_dispatch() -> Result:
    """transcribe(model_kind='podlodka_fp16'/'podlodka_q8') routes to the
    local whisper path with the kind forwarded for weight selection."""
    import dictate_mac.transcriber as t

    calls: dict = {}

    def fake_local(
        audio: np.ndarray, language: str, model_kind: str = "local"
    ) -> str:
        calls["kind"] = model_kind
        calls["language"] = language
        return "podlodka-text"

    real_local = t._transcribe_local
    try:
        t._transcribe_local = fake_local
        audio = _synth_speech_like(seconds_total=1.0, speech_seconds=0.5)
        out = t.transcribe(
            audio, language="ru", model_kind=t.MODEL_KIND_PODLODKA_FP16
        )
        if out != "podlodka-text" or calls.get("kind") != t.MODEL_KIND_PODLODKA_FP16:
            return Result(
                "podlodka-dispatch",
                False,
                f"fp16 routing wrong: out={out!r} calls={calls}",
            )
        out = t.transcribe(
            audio, language="en", model_kind=t.MODEL_KIND_PODLODKA_Q8
        )
        if out != "podlodka-text" or calls.get("kind") != t.MODEL_KIND_PODLODKA_Q8:
            return Result(
                "podlodka-dispatch",
                False,
                f"q8 routing wrong: out={out!r} calls={calls}",
            )
    finally:
        t._transcribe_local = real_local

    return Result(
        "podlodka-dispatch",
        True,
        "both podlodka kinds route to the local whisper path with kind forwarded",
    )


def test_podlodka_fp16_model_load() -> Result:
    """Podlodka fp16 weights download (first run) and load into RAM.

    Loading a second whisper-family model releases whichever one
    occupied the slot before it, so at most one whisper copy is
    resident alongside GigaAM.
    """
    return _check_model_load(
        "podlodka-fp16-model-load", MODEL_KIND_PODLODKA_FP16, model_loaded
    )


def test_podlodka_fp16_asr_smoke() -> Result:
    return _check_asr_smoke("podlodka-fp16-asr-smoke", MODEL_KIND_PODLODKA_FP16)


def test_podlodka_q8_model_load() -> Result:
    """Podlodka q8 weights download (first run) and load into RAM."""
    return _check_model_load(
        "podlodka-q8-model-load", MODEL_KIND_PODLODKA_Q8, model_loaded
    )


def test_podlodka_q8_asr_smoke() -> Result:
    return _check_asr_smoke("podlodka-q8-asr-smoke", MODEL_KIND_PODLODKA_Q8)


def test_warmup_failure_retryable() -> Result:
    """A failed warmup must not be terminal: the machine publishes a
    retryable ERROR with the hotkey watcher still armed, and the next
    Right Option press re-runs the warmup into READY."""
    import asyncio

    import dictate_mac.state as state_mod
    from dictate_mac.hotkey import HotkeyEdge, HotkeyEvent
    from dictate_mac.state import DictationMachine, Settings, State

    calls = {"warm": 0}

    def fake_is_cached(model_kind: str = "local") -> bool:
        return True

    def fake_ensure_warm(on_phase=None, model_kind: str = "local"):
        calls["warm"] += 1
        if on_phase is not None:
            if calls["warm"] == 1:
                on_phase("error", "simulated warmup failure")
            else:
                on_phase("ready", "")

        class _Thread:
            def is_alive(self) -> bool:
                return False

        return _Thread()

    class _FakeWatcher:
        def __init__(self) -> None:
            self.started = False

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            pass

        def is_alive(self) -> bool:
            return True

    async def scenario() -> tuple[bool, str]:
        machine = DictationMachine(settings=Settings(model_kind="local"))
        fake_watcher = _FakeWatcher()
        machine._watcher = fake_watcher  # type: ignore[attr-defined]
        real_cached = state_mod.is_model_cached
        real_warm = state_mod.ensure_warm_async
        state_mod.is_model_cached = fake_is_cached
        state_mod.ensure_warm_async = fake_ensure_warm
        try:
            task = asyncio.create_task(machine.run())
            for _ in range(200):
                await asyncio.sleep(0.01)
                if machine.state == State.ERROR:
                    break
            else:
                machine.stop()
                return False, "machine never reached ERROR after failed warmup"
            if not machine.warmup_failed:
                machine.stop()
                return False, "warmup_failed flag not set after failed warmup"
            if not fake_watcher.started:
                machine.stop()
                return False, "hotkey watcher not armed after failed warmup"
            machine._hotkey_queue.put_nowait(
                HotkeyEvent(edge=HotkeyEdge.PRESS, flags=0, keycode=0x3D)
            )
            for _ in range(200):
                await asyncio.sleep(0.01)
                if machine.state == State.READY:
                    break
            else:
                machine.stop()
                return False, f"retry did not reach READY (state={machine.state})"
            machine.stop()
            await asyncio.wait_for(task, timeout=2.0)
        finally:
            state_mod.is_model_cached = real_cached
            state_mod.ensure_warm_async = real_warm
        return True, ""

    try:
        ok, detail = asyncio.run(scenario())
    except Exception as exc:  # noqa: BLE001
        return Result("warmup-retry", False, f"raised: {exc}")
    if not ok:
        return Result("warmup-retry", False, detail)
    if calls["warm"] != 2:
        return Result(
            "warmup-retry",
            False,
            f"expected 2 warmup attempts, got {calls['warm']}",
        )
    return Result(
        "warmup-retry",
        True,
        "failed warmup stays retryable; Right Option re-runs warmup → READY",
    )


def test_transcribe_error_marker() -> Result:
    """An ASR failure must not end in silence: ``_stop_and_process``
    types a one-line error marker (HTTP body stripped) and returns to
    READY."""
    import asyncio

    import dictate_mac.state as state_mod
    from dictate_mac.state import DictationMachine, Settings, State

    typed: list[str] = []

    class _FakeRecorder:
        def stop(self):  # noqa: ANN001, ANN202
            return np.zeros(16000, dtype=np.float32)

    def fake_transcribe(*args, **kwargs):  # noqa: ANN002, ANN003
        raise RuntimeError(
            "ASR endpoint returned HTTP 503 "
            "'{\"error\":{\"message\":\"Provider returned 429\",\"code\":429}}'"
        )

    real_trim = state_mod.trim_silence
    real_save = state_mod._save_last_recording
    real_transcribe = state_mod.asr_transcribe
    real_emit = state_mod.emit_text
    real_play = state_mod._play
    state_mod.trim_silence = lambda audio: audio
    state_mod._save_last_recording = lambda audio: None
    state_mod.asr_transcribe = fake_transcribe
    state_mod.emit_text = lambda *args: typed.append(args[0])
    state_mod._play = lambda sound: None
    try:

        async def scenario() -> State:
            machine = DictationMachine(settings=Settings(model_kind="local"))
            with machine._state_lock:
                machine._state_value = State.RECORDING
            machine._recorder = _FakeRecorder()  # type: ignore[attr-defined]
            await machine._stop_and_process()
            return machine.state

        final_state = asyncio.run(scenario())
    except Exception as exc:  # noqa: BLE001
        return Result("error-marker", False, f"raised: {exc}")
    finally:
        state_mod.trim_silence = real_trim
        state_mod._save_last_recording = real_save
        state_mod.asr_transcribe = real_transcribe
        state_mod.emit_text = real_emit
        state_mod._play = real_play
    if final_state != State.READY:
        return Result(
            "error-marker",
            False,
            f"machine ended in {final_state}, expected READY",
        )
    if typed != ["[dictate: ASR endpoint returned HTTP 503] "]:
        return Result("error-marker", False, f"typed {typed!r}")
    return Result(
        "error-marker",
        True,
        "ASR failure types '[dictate: …]' marker (body stripped) and returns to READY",
    )


def test_recorder_portaudio_retry() -> Result:
    """When the first ``sd.InputStream`` open fails with a PortAudioError
    (stale device snapshot after a topology change), Recorder must
    re-initialise PortAudio and retry once instead of failing."""
    import dictate_mac.audio as audio_mod

    calls = {"open": 0, "terminate": 0, "initialize": 0}

    class _FakeStream:
        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    real_input_stream = audio_mod.sd.InputStream
    real_terminate = audio_mod.sd._terminate
    real_initialize = audio_mod.sd._initialize

    def fake_input_stream(**kwargs):  # noqa: ARG001
        calls["open"] += 1
        if calls["open"] == 1:
            raise audio_mod.sd.PortAudioError("Internal PortAudio error", -9986)
        return _FakeStream()

    def fake_terminate() -> None:
        calls["terminate"] += 1

    def fake_initialize() -> None:
        calls["initialize"] += 1

    try:
        audio_mod.sd.InputStream = fake_input_stream
        audio_mod.sd._terminate = fake_terminate
        audio_mod.sd._initialize = fake_initialize
        rec = Recorder()
        rec.start()
        audio = rec.stop()
    except Exception as exc:  # noqa: BLE001
        return Result(
            "recorder-portaudio-retry",
            False,
            f"retry path raised: {exc}",
        )
    finally:
        audio_mod.sd.InputStream = real_input_stream
        audio_mod.sd._terminate = real_terminate
        audio_mod.sd._initialize = real_initialize

    if calls["open"] != 2 or calls["terminate"] != 1 or calls["initialize"] != 1:
        return Result(
            "recorder-portaudio-retry",
            False,
            f"unexpected call pattern: {calls} (expected 2 opens, 1 terminate, 1 initialize)",
        )
    if audio.size != 0:
        return Result(
            "recorder-portaudio-retry",
            False,
            f"expected empty buffer from fake stream, got {audio.size} samples",
        )
    return Result(
        "recorder-portaudio-retry",
        True,
        "first open failed with -9986, PortAudio re-initialised, retry succeeded",
    )


def test_hotkey_escape_event() -> Result:
    """A synthetic Esc keyDown reaches the hotkey queue as a PRESS with
    keycode 0x35; Esc with Cmd held is filtered out."""
    import queue as queue_mod

    from Quartz import (
        CGEventCreateKeyboardEvent,
        CGEventSetFlags,
        kCGEventFlagMaskCommand,
        kCGEventKeyDown,
    )

    from dictate_mac.hotkey import K_VK_ESCAPE, HotkeyWatcher

    q: queue_mod.Queue = queue_mod.Queue()
    watcher = HotkeyWatcher(q)

    plain_esc = CGEventCreateKeyboardEvent(None, K_VK_ESCAPE, True)
    watcher._handle_event(kCGEventKeyDown, plain_esc)

    cmd_esc = CGEventCreateKeyboardEvent(None, K_VK_ESCAPE, True)
    CGEventSetFlags(cmd_esc, kCGEventFlagMaskCommand)
    watcher._handle_event(kCGEventKeyDown, cmd_esc)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue_mod.Empty:
            break

    if len(events) != 1:
        return Result(
            "hotkey-escape-event",
            False,
            f"expected exactly 1 event (plain Esc), got {len(events)}",
        )
    ev = events[0]
    if ev.keycode != K_VK_ESCAPE or ev.edge.value != "press":
        return Result(
            "hotkey-escape-event",
            False,
            f"unexpected event: {ev!r}",
        )
    return Result(
        "hotkey-escape-event",
        True,
        "plain Esc queued as cancel press; Cmd+Esc filtered out",
    )


def test_vad_pause_clamp() -> Result:
    """Internal pauses longer than the cap are shortened to exactly it.

    Mocks silero's ``get_speech_timestamps`` so the check is
    deterministic (the real model is tuned for real speech and may not
    fire on synthetic audio): two 1 s speech segments separated by a
    3 s pause, 300 ms pad each side, 600 ms cap → the output must hold
    the two padded segments with at most a 600 ms pause between them.
    """
    from unittest import mock

    sr = SAMPLE_RATE
    seg = np.full(sr, 0.5, dtype=np.float32)  # 1 s "speech"
    gap = np.zeros(3 * sr, dtype=np.float32)  # 3 s pause
    audio = np.concatenate([np.zeros(sr, dtype=np.float32), seg, gap, seg,
                            np.zeros(sr, dtype=np.float32)])
    pad = int(0.3 * sr)
    seg1 = {"start": sr - pad, "end": 2 * sr + pad}
    seg2 = {"start": 5 * sr - pad, "end": 6 * sr + pad}
    with mock.patch(
        "silero_vad.get_speech_timestamps", return_value=[seg1, seg2]
    ):
        out = trim_silence(audio, speech_pad_ms=300, max_internal_pause_ms=600)
    # total = two padded segments (1.6 s each) + residual gap capped so the
    # whole internal pause is 600 ms → residual = 600 - 2*300 = 0 samples
    expected = 2 * (sr + 2 * pad)
    if out.size != expected:
        return Result(
            "vad-pause-clamp",
            False,
            f"expected {expected} samples (2 padded segments, 600 ms pause), got {out.size}",
        )
    return Result(
        "vad-pause-clamp",
        True,
        "3 s internal pause shortened to the 600 ms cap",
    )


def run_all(*, with_mic: bool = True, language: str = "auto") -> List[Result]:
    tests: List[Callable[[], Result]] = [
        test_model_load,
        test_vad_silence,
        test_vad_speech_like,
        test_vad_pause_clamp,
        lambda: test_asr_smoke(language=language),
        test_gigaam_model_load,
        test_gigaam_asr_smoke,
        test_gigaam_v4_model_load,
        test_gigaam_v4_asr_smoke,
        test_typer_dispatch,
        test_paste_clipboard_roundtrip,
        test_ssl_certifi_on_disk,
        test_config_v1_migration_keeps_language,
        test_config_v3_kind_migrates_to_v4,
        test_config_invalid_endpoint_rejected,
        test_config_missing_api_fields_when_kind_local,
        test_config_local_kinds_valid,
        test_audio_to_wav_bytes_round_trip,
        test_last_recording_wav_saved,
        test_api_transcribe_sends_model_id_and_bearer,
        test_api_transcribe_omits_language_when_auto,
        test_models_endpoint_check_accepts_and_rejects,
        test_gigaam_dispatch,
        test_gigaam_v4_dispatch,
        test_gigaam_v4_load_contract,
        test_cache_ref_contract,
        test_gigaam_v4_window_stitching,
        test_whisper_decode_options,
        test_gigaam_chunking,
        test_podlodka_dispatch,
        test_warmup_failure_retryable,
        test_transcribe_error_marker,
        test_recorder_portaudio_retry,
        test_hotkey_escape_event,
        # Podlodka variants — real download + load + inference. Each
        # whisper-family load releases the previous one, so at most one
        # multi-GB whisper copy is resident alongside GigaAM.
        test_podlodka_fp16_model_load,
        test_podlodka_fp16_asr_smoke,
        test_podlodka_q8_model_load,
        test_podlodka_q8_asr_smoke,
    ]
    if with_mic:
        tests.append(lambda: test_mic_roundtrip(language=language))
    results: List[Result] = []
    for t in tests:
        logger.info("running %s …", t.__name__)
        try:
            r = t()
        except Exception as exc:  # noqa: BLE001
            logger.exception("check %s raised", t.__name__)
            r = Result(t.__name__, False, f"raised: {exc}")
        results.append(r)
    return results


def cmd_selftest(args: argparse.Namespace) -> int:
    results = run_all(with_mic=not args.no_mic, language=args.language)
    width = max(len(r.name) for r in results)
    failed = sum(1 for r in results if not r.ok)
    for r in results:
        marker = "PASS" if r.ok else "FAIL"
        print(f"  [{marker}] {r.name:<{width}}  {r.detail}")
    print()
    if failed:
        print(f"selftest: {failed} failure(s) out of {len(results)}")
        return 1
    print(f"selftest: all {len(results)} checks passed")
    return 0
