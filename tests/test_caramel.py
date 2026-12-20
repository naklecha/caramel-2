"""Fast, weight-free unit tests for caramel-2.

No model weights, no network, no MLX GPU. Tests run on Linux, macOS and
Windows against synthetic audio and the pure-Python/DSP/web code paths.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import caramel  # noqa: E402
import web  # noqa: E402

SR = caramel.SAMPLE_RATE


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    """Stands in for tokenizers.Tokenizer so tests need no tokenizer.json."""

    def encode(self, text, add_special_tokens=False):
        class _Out:
            ids = [ord(c) % 1000 for c in text]
        return _Out()


def _tokenizer():
    tok = caramel.CaramelTokenizer.__new__(caramel.CaramelTokenizer)
    tok._tok = _FakeTokenizer()
    return tok


def test_tokenizer_rejects_empty_text():
    with pytest.raises(ValueError):
        _tokenizer().encode("")


def test_tokenizer_rejects_whitespace_only_text():
    with pytest.raises(ValueError):
        _tokenizer().encode("   \n\t ")


def test_tokenizer_starts_with_bos():
    ids = _tokenizer().encode("hello")
    assert ids[0] == caramel.BOS_ID


def test_tokenizer_maps_pause_tokens():
    ids = _tokenizer().encode("a <p:500> b")
    assert caramel.PAUSE_TOKENS["<p:500>"] in ids


def test_tokenizer_collapses_whitespace():
    a = _tokenizer().encode("hello    world")
    b = _tokenizer().encode("hello world")
    assert a == b


def test_tokenizer_handles_unicode():
    ids = _tokenizer().encode("café — naïve 日本語")
    assert ids[0] == caramel.BOS_ID
    assert len(ids) > 1


# ---------------------------------------------------------------------------
# Guidance schedule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(caramel.SCHEDULES))
def test_schedule_shapes_and_dtypes(name):
    t_span, w, zero = caramel._guidance_schedule(16, name)
    assert t_span.shape == (17,)
    assert w.shape == (16,)
    assert t_span.dtype == np.float32
    assert w.dtype == np.float32
    assert np.isfinite(t_span).all()
    assert np.isfinite(w).all()


@pytest.mark.parametrize("name", list(caramel.SCHEDULES))
def test_schedule_endpoints(name):
    t_span, w, zero = caramel._guidance_schedule(16, name)
    assert pytest.approx(float(t_span[0]), abs=1e-5) == 1.0
    assert pytest.approx(float(t_span[-1]), abs=1e-5) == 0.0
    assert float(w[0]) == 0.0
    kind, lo, hi = caramel.SCHEDULES[name]
    assert pytest.approx(float(w[-1]), abs=1e-4) == (lo if kind == "flat" else hi)


@pytest.mark.parametrize("n_steps", [2, 3, 5, 10, 16, 32])
def test_schedule_any_step_count(n_steps):
    t_span, w, zero = caramel._guidance_schedule(n_steps)
    assert len(t_span) == n_steps + 1
    assert len(w) == n_steps
    assert zero >= 1


def test_schedule_unknown_name_raises():
    with pytest.raises(KeyError):
        caramel._guidance_schedule(16, "nope")


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------

def _candidate(sig, stopped=True):
    patches = np.stack([sig[:64], sig[64:128]], axis=0).astype(np.float32)
    return (patches, sig, stopped)


def _speechlike(seconds=1.0, f0=130.0):
    n = int(seconds * SR)
    t = np.arange(n, dtype=np.float32) / SR
    x = np.zeros(n, dtype=np.float32)
    for k, a in ((1, 0.5), (2, 0.25), (3, 0.12)):
        x += a * np.sin(2 * np.pi * f0 * k * t).astype(np.float32)
    return (0.4 * x).astype(np.float32)


def test_score_single_candidate_returns_zero():
    ref = _speechlike(0.2)[:64]
    assert caramel._score_candidates([_candidate(_speechlike())], ref, SR) == 0


def test_score_returns_valid_index():
    ref = _speechlike(0.2)[:64]
    cands = [_candidate(_speechlike(1.0)), _candidate(_speechlike(0.8))]
    idx = caramel._score_candidates(cands, ref, SR)
    assert idx in (0, 1)


def test_score_prefers_stopped_candidate():
    ref = _speechlike(0.2)[:64]
    good = _candidate(_speechlike(1.0), stopped=True)
    bad = _candidate(_speechlike(1.0), stopped=False)
    assert caramel._score_candidates([bad, good], ref, SR) == 1


def test_score_handles_silence():
    ref = _speechlike(0.2)[:64]
    cands = [_candidate(np.zeros(SR // 2, dtype=np.float32)),
             _candidate(np.zeros(SR // 2, dtype=np.float32))]
    assert caramel._score_candidates(cands, ref, SR) in (0, 1)


# ---------------------------------------------------------------------------
# Mastering
# ---------------------------------------------------------------------------

def test_master_audio_passes_silence_through():
    sig = np.zeros(2048, dtype=np.float32)
    out = caramel._master_audio(sig, SR)
    assert out.dtype == np.float32
    assert out.shape == sig.shape
    assert np.array_equal(out, sig)


def test_master_audio_returns_float32_and_finite():
    sig = _speechlike(0.5)
    out = caramel._master_audio(sig, SR)
    assert out.dtype == np.float32
    assert out.shape == sig.shape
    assert np.isfinite(out).all()


def test_master_audio_respects_ceiling():
    sig = _speechlike(0.5) * 4.0
    out = caramel._master_audio(sig, SR)
    ceiling = 10.0 ** (-1.35 / 20.0)
    assert float(np.max(np.abs(out))) <= ceiling + 1e-4


def test_master_audio_short_input_does_not_crash():
    sig = _speechlike(0.001)
    out = caramel._master_audio(sig, SR)
    assert out.shape == sig.shape


# ---------------------------------------------------------------------------
# Web helpers
# ---------------------------------------------------------------------------

def test_list_generations_empty_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "OUT_DIR", tmp_path)
    assert web._list_generations() == []


def test_list_generations_returns_durations(tmp_path, monkeypatch):
    import soundfile as sf
    monkeypatch.setattr(web, "OUT_DIR", tmp_path)
    sf.write(str(tmp_path / "a.wav"), _speechlike(0.1), SR, subtype="PCM_24")
    items = web._list_generations()
    assert len(items) == 1
    assert items[0]["name"] == "a.wav"
    assert pytest.approx(items[0]["duration"], abs=1e-3) == 0.1


def test_list_generations_skips_corrupt_files(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "OUT_DIR", tmp_path)
    (tmp_path / "broken.wav").write_bytes(b"not a wav")
    assert web._list_generations() == []


def _gate(host, content_type="application/json", origin=None):
    from email.message import Message
    headers = Message()
    headers["Host"] = host
    headers["Content-Type"] = content_type
    if origin is not None:
        headers["Origin"] = origin
    handler = web.Handler.__new__(web.Handler)
    handler.headers = headers
    handler.server = type("S", (), {"server_port": 7860})()
    return handler._from_local_page()


def test_local_page_gate_rejects_foreign_host():
    assert _gate("evil.example:7860") is False


def test_local_page_gate_accepts_localhost():
    assert _gate("127.0.0.1:7860") is True
    assert _gate("localhost:7860") is True


def test_local_page_gate_rejects_wrong_content_type():
    assert _gate("127.0.0.1:7860", content_type="text/plain") is False


def test_local_page_gate_rejects_cross_origin():
    assert _gate("127.0.0.1:7860", origin="http://evil.example") is False


class _FailingEngine:
    def generate(self, *a, **k):
        raise RuntimeError("model exploded")


class _FailingModel:
    def submit(self, fn, *a, **k):
        class _F:
            def result(self):
                raise RuntimeError("model exploded")
        return _F()


def _serve(engine=None, model=None):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    srv.engine = engine or _FailingEngine()
    srv.model = model or _FailingModel()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _post(port, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_post_reports_error_as_json():
    srv = _serve()
    try:
        code, body = _post(srv.server_address[1], {"text": "hello"})
        assert code in (400, 500)
        assert "error" in json.loads(body)
    finally:
        srv.shutdown()
        srv.server_close()


def _raw_post(port, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/generate",
        data=body,
        headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_post_zero_length_body_is_400():
    """The Content-Length guard rejects an empty body before the model runs."""
    srv = _serve()
    try:
        assert _raw_post(srv.server_address[1], b"") == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_invalid_json_is_400():
    srv = _serve()
    try:
        assert _raw_post(srv.server_address[1], b"not json at all") == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_oversized_body_is_rejected():
    """An over-limit body must not reach the model.

    The handler rejects on Content-Length before reading the body, so the
    client can see either a 400 or a dropped connection.
    """
    srv = _serve()
    try:
        try:
            code = _raw_post(srv.server_address[1], b"x" * (web.MAX_REQUEST_BYTES + 1))
        except (ConnectionResetError, BrokenPipeError, urllib.error.URLError):
            code = 400
        assert code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_generation_download_rejects_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "OUT_DIR", tmp_path)
    srv = _serve()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/generations/..%2F..%2Fetc%2Fpasswd"
        try:
            urllib.request.urlopen(url, timeout=10)
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        assert code == 404
    finally:
        srv.shutdown()
        srv.server_close()
