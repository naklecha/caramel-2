#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, bounded benchmark and fidelity harness for Caramel-2.

This file was added to the fork for reproducible performance measurement.  It
does not change upstream behaviour.  All workloads use fixed seeds and fixed
inputs, are performed in isolated subprocesses (so peak RSS is meaningful), and
compare outputs against references committed under benchmarks/refs/.

Modified 2026-12-17: cross-platform memory/CPU metadata fallbacks (psutil,
tracemalloc, Windows ctypes) and explicit UTF-8 file/subprocess encoding so the
harness can be imported and inspected from native Windows and Linux.

Usage:
    python bench.py --out benchmarks/baseline.json --write-refs benchmarks/refs
    python bench.py --out benchmarks/results/<name>.json --compare benchmarks/baseline.json
    python bench.py --out benchmarks/final.json --compare <base.json> --embed-baseline
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

ROOT = Path(__file__).resolve().parent
DEFAULT_REFS = ROOT / "benchmarks" / "refs"
SEED = 20261217

TOLERANCES = {
    # Float outputs are checked with absolute + RMS tolerances.  The upstream
    # baseline is compared against itself in the exact same environment.
    "master_out": {"max_abs": 1e-5, "rms": 1e-6},
    "vocoder_out": {"max_abs": 1e-4, "rms": 1e-5},
    "time_table_out": {"max_abs": 0.5, "rms": 1e-2},
    "schedule_t": {"max_abs": 1e-6, "rms": 1e-6},
    "schedule_w": {"max_abs": 1e-6, "rms": 1e-6},
    "score_indices": {"max_abs": 0, "rms": 0},
}

SUITE_TIMEOUTS = {
    "tokenizer": 120,
    "schedule": 180,
    "master_audio": 120,
    "score_candidates": 120,
    "vocoder": 180,
    "engine_load": 360,
    "web": 180,
}
WORKER_SUITES = (
    "tokenizer",
    "schedule",
    "master_audio",
    "score_candidates",
    "vocoder",
    "engine_load",
    "web",
)
ALL_SUITES = ("startup",) + WORKER_SUITES

TIMING_REPEATS = {
    "tokenizer": 5,
    "guidance_schedule": 5,
    "time_table": 5,
    "master_audio": 5,
    "score_candidates": 5,
    "vocoder_decode": 3,
    "web": 25,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _tmp_root() -> Path:
    p = Path("/tmp/opencode")
    return p if p.is_dir() else Path(tempfile.gettempdir())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stats_ms(times_s: list[float]) -> dict:
    vals = [t * 1000.0 for t in times_s]
    return {
        "n": len(vals),
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "mean": statistics.fmean(vals),
        "raw_ms": vals,
    }


def _single_ms(elapsed_s: float) -> dict:
    return _stats_ms([elapsed_s])


def _rss_mb() -> float:
    if resource is not None:
        # Linux reports ru_maxrss in KiB; macOS reports bytes.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
    try:
        import psutil  # optional cross-platform fallback
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    import tracemalloc
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    current, peak = tracemalloc.get_traced_memory()
    return max(current, peak) / (1024.0 * 1024.0)


def _json_sha256(obj) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _write_json(path: Path | None, data: dict) -> None:
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path is None:
        sys.stdout.write(text)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Worker: deterministic workloads
# ---------------------------------------------------------------------------

def _array_fidelity(name: str, arr, cfg: dict) -> dict:
    """Save a reference array if requested and compare against the reference."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    out = {
        "sha256": _sha256_bytes(arr.tobytes()),
        "shape": list(arr.shape),
        "nbytes": int(arr.nbytes),
    }
    write_dir = cfg.get("write_refs_dir")
    if write_dir:
        p = Path(write_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.save(p / f"{name}.npy", arr)

    refs_dir = cfg.get("refs_dir")
    ref_path = Path(refs_dir) / f"{name}.npy" if refs_dir else None
    if ref_path is not None and ref_path.is_file():
        ref = np.load(ref_path)
        if ref.shape != arr.shape:
            out.update({
                "passed": False,
                "reason": f"shape mismatch: baseline={list(ref.shape)} current={list(arr.shape)}",
            })
        else:
            diff = np.abs(arr.astype(np.float64) - ref.astype(np.float64))
            max_abs = float(diff.max()) if diff.size else 0.0
            rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
            tol = TOLERANCES[name]
            out.update({
                "max_abs_diff": max_abs,
                "rms_diff": rms,
                "tolerance": tol,
                "passed": bool(max_abs <= tol["max_abs"] and rms <= tol["rms"]),
            })
    elif write_dir:
        out.update({"status": "baseline_written", "passed": None})
    else:
        out.update({"status": "no_reference", "passed": None})
    return out


def _worker_tokenizer(cfg: dict) -> dict:
    import caramel

    tok = caramel.CaramelTokenizer(caramel.WEIGHTS / "tokenizer.json")
    text = "Hey, um... I'm Caramel. <p:500> This is actually my voice."
    ids = tok.encode(text)
    for _ in range(5):
        if tok.encode(text) != ids:
            raise AssertionError("non-deterministic tokenizer output")

    n_batch = 1000
    for _ in range(2):
        for _ in range(n_batch):
            tok.encode(text)
    runs = []
    for _ in range(TIMING_REPEATS["tokenizer"]):
        t0 = time.perf_counter()
        for _ in range(n_batch):
            tok.encode(text)
        runs.append(time.perf_counter() - t0)

    # Convert batch-of-1000 timings to per-encode latency.
    per_op = [r / n_batch for r in runs]
    med = statistics.median(per_op)
    return {
        "peak_rss_mb": _rss_mb(),
        "workloads": {
            "encode": {
                "latency_ms": _stats_ms(per_op),
                "batch_1000_ms": _stats_ms(runs),
                "throughput": {"value": 1.0 / med if med > 0 else 0.0, "unit": "encodes/s"},
            }
        },
        "digests": {"text_ids_sha256": _json_sha256(ids), "token_count": len(ids)},
    }


def _worker_schedule(cfg: dict) -> dict:
    import numpy as np
    import mlx.core as mx
    import caramel

    # 1. Pure-numpy guidance schedule construction (4 real schedules).
    n_batch = 1000
    names = tuple(caramel.SCHEDULES)
    for _ in range(10):
        caramel._guidance_schedule(16, names[0])
    runs = []
    for _ in range(TIMING_REPEATS["guidance_schedule"]):
        t0 = time.perf_counter()
        for _ in range(n_batch):
            for name in names:
                caramel._guidance_schedule(16, name)
        runs.append((time.perf_counter() - t0) / (n_batch * len(names)))
    med = statistics.median(runs)

    t_span, w_np, zero = caramel._guidance_schedule(16, "cosine125_180")
    schedule_fid = {
        "schedule_t": _array_fidelity("schedule_t", t_span, cfg),
        "schedule_w": _array_fidelity("schedule_w", w_np, cfg),
    }
    schedule_ok = all(v.get("passed") is not False for v in schedule_fid.values())

    # 2. FlowEstimator.time_table with the real time_mlp / delta_time_mlp
    #    weights from model.safetensors.  Only those 8 tensors (~8.4 MB) are
    #    materialised, keeping this bounded while running the exact production
    #    method and inputs from _get_schedule(16, "cosine125_180").
    cfg_json = json.loads((caramel.WEIGHTS / "config.json").read_text(encoding="utf-8"))
    b = cfg_json["backbone"]
    local_rope = caramel.RotaryTable(
        cfg_json["flow"]["head_dim"], b["rope_theta"], b["max_pos"],
        b["rope_orig_max_pos"], b["rope_short_factor"], b["rope_long_factor"], 64,
    )
    est = caramel.FlowEstimator(
        cfg_json["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg_json["feat_dim"],
    )
    raw = mx.load(str(caramel.WEIGHTS / "model.safetensors"))
    needed = {}
    for k, v in raw.items():
        if (k.startswith("feat_decoder.estimator.time_mlp.")
                or k.startswith("feat_decoder.estimator.delta_time_mlp.")):
            needed[k[len("feat_decoder.estimator."):]] = v.astype(mx.bfloat16)
    est.load_weights(list(needed.items()), strict=False)
    mx.eval(*needed.values())

    for _ in range(2):
        out = est.time_table(t_span)
        mx.eval(out)
    tt_runs = []
    last_tt = None
    for _ in range(TIMING_REPEATS["time_table"]):
        t0 = time.perf_counter()
        last_tt = est.time_table(t_span)
        mx.eval(last_tt)
        tt_runs.append(time.perf_counter() - t0)
    tt_np = np.array(last_tt.astype(mx.float32))
    tt_fid = _array_fidelity("time_table_out", tt_np, cfg)
    tt_med = statistics.median(tt_runs)

    return {
        "peak_rss_mb": _rss_mb(),
        "workloads": {
            "guidance_schedule": {
                "latency_ms": _stats_ms(runs),
                "throughput": {"value": 1.0 / med if med > 0 else 0.0, "unit": "schedules/s"},
                "fidelity": schedule_fid,
                "correctness": {
                    "zero": zero,
                    "shapes": {"t": list(t_span.shape), "w": list(w_np.shape)},
                    "all_finite": bool(np.isfinite(t_span).all() and np.isfinite(w_np).all()),
                    "passed": bool(schedule_ok and np.isfinite(t_span).all() and np.isfinite(w_np).all()),
                },
            },
            "time_table": {
                "latency_ms": _stats_ms(tt_runs),
                "throughput": {"value": 1.0 / tt_med if tt_med > 0 else 0.0, "unit": "calls/s"},
                "fidelity": tt_fid,
            },
        },
        "digests": {"schedule_t_w_sha256": _json_sha256([t_span.tolist(), w_np.tolist()])},
    }


def _master_signal():
    import numpy as np

    sr = 48000
    rng = np.random.default_rng(1234)
    t = np.arange(int(2.5 * sr)) / sr
    sig = (
        0.3 * np.sin(2 * np.pi * 140 * t)
        + 0.12 * np.sin(2 * np.pi * 280 * t)
        + 0.05 * np.sin(2 * np.pi * 420 * t)
        + 0.01 * rng.standard_normal(len(t))
    ).astype(np.float32)
    return sig, sr


def _worker_master_audio(cfg: dict) -> dict:
    import caramel

    sig, sr = _master_signal()
    caramel._master_audio(sig, rate=sr)  # warmup (filter/Meter/subprocess path)
    runs = []
    out = None
    for _ in range(TIMING_REPEATS["master_audio"]):
        t0 = time.perf_counter()
        out = caramel._master_audio(sig, rate=sr)
        runs.append(time.perf_counter() - t0)
    fid = _array_fidelity("master_out", out, cfg)
    med = statistics.median(runs)
    return {
        "peak_rss_mb": _rss_mb(),
        "workloads": {
            "master_audio": {
                "latency_ms": _stats_ms(runs),
                "throughput": {
                    "value": (len(sig) / sr) / med if med > 0 else 0.0,
                    "unit": "audio_s/s",
                },
                "fidelity": fid,
                "output_samples": int(len(out)),
            }
        },
        "digests": {
            "master_params": {"sample_rate": sr, "signal_len": int(len(sig))},
            "master_sha256": _sha256_bytes(out.astype("<f4").tobytes()),
        },
    }


def _score_case(seed: int):
    import numpy as np

    sr = 48000
    rng = np.random.default_rng(seed)
    t = np.arange(int(3.0 * sr)) / sr
    candidates = []
    for k in range(4):
        f0 = 110.0 + 45.0 * k
        tone = 0.25 * np.sin(2 * np.pi * f0 * t) + 0.08 * np.sin(2 * np.pi * 2 * f0 * t)
        if k == 1:
            wav = (0.5 * tone + 0.12 * rng.standard_normal(len(t))).astype(np.float32)
        elif k == 2:
            wav = (0.9 * tone + 0.006 * rng.standard_normal(len(t))).astype(np.float32)
        else:
            wav = (tone + 0.03 * rng.standard_normal(len(t))).astype(np.float32)
        patches = rng.standard_normal((12, 4, 64)).astype(np.float32)
        stopped = k != 3
        candidates.append((patches, wav, stopped))
    ref = candidates[2][0].copy() if seed % 2 == 0 else candidates[0][0].copy()
    return candidates, ref


def _worker_score_candidates(cfg: dict) -> dict:
    import numpy as np
    import caramel

    seeds = (101, 202, 303)
    indices = []
    for seed in seeds:
        candidates, ref = _score_case(seed)
        indices.append(int(caramel._score_candidates(candidates, ref)))
    indices_arr = np.asarray(indices, dtype=np.int64).astype(np.float32)

    candidates, ref = _score_case(seeds[0])
    caramel._score_candidates(candidates, ref)  # warmup
    runs = []
    for _ in range(TIMING_REPEATS["score_candidates"]):
        t0 = time.perf_counter()
        idx = caramel._score_candidates(candidates, ref)
        runs.append(time.perf_counter() - t0)
        if int(idx) != indices[0]:
            raise AssertionError("non-deterministic candidate selection")

    fid_idx = _array_fidelity("score_indices", indices_arr, cfg)
    med = statistics.median(runs)
    return {
        "peak_rss_mb": _rss_mb(),
        "workloads": {
            "score_4_candidates": {
                "latency_ms": _stats_ms(runs),
                "throughput": {"value": 1.0 / med if med > 0 else 0.0, "unit": "calls/s"},
                "fidelity": {"selected_indices": fid_idx},
                "selected_indices": indices,
            }
        },
        "digests": {"score_indices_sha256": _sha256_bytes(indices_arr.astype("<f4").tobytes())},
    }


def _vocoder_latent():
    import numpy as np

    rng = np.random.default_rng(42)
    return rng.standard_normal((1, 4, 64)).astype(np.float32)


def _worker_vocoder(cfg: dict) -> dict:
    import numpy as np
    import mlx.core as mx
    import caramel

    cfg_json = json.loads((caramel.WEIGHTS / "config.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    voc = caramel.CaramelVocoder(caramel.WEIGHTS / "vocoder.safetensors", cfg_json["vocoder_rates"])
    load_s = time.perf_counter() - t0

    lat_np = _vocoder_latent()
    lat = mx.array(lat_np)

    # Warmup then repeated timed full decodes of one 4-frame patch (0.16 s audio).
    out = voc.decode(lat)
    mx.eval()
    runs = []
    for _ in range(TIMING_REPEATS["vocoder_decode"]):
        t0 = time.perf_counter()
        out = voc.decode(lat)
        runs.append(time.perf_counter() - t0)

    fid = _array_fidelity("vocoder_out", out, cfg)

    # Streaming equivalence: decode 2 + 2 frames with state and compare with full.
    state = {}
    c1 = voc.decode(mx.array(lat_np[:, :2, :]), state)
    c2 = voc.decode(mx.array(lat_np[:, 2:, :]), state)
    stream = np.concatenate([c1, c2])
    if stream.shape != out.shape:
        stream_diff = {"passed": False, "reason": f"shape mismatch {stream.shape} vs {out.shape}"}
    else:
        diff = np.abs(stream.astype(np.float64) - out.astype(np.float64))
        max_abs = float(diff.max()) if diff.size else 0.0
        rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
        stream_diff = {
            "max_abs_diff": max_abs,
            "rms_diff": rms,
            "tolerance": {"max_abs": 1e-4, "rms": 1e-5},
            "passed": bool(max_abs <= 1e-4 and rms <= 1e-5),
        }

    med = statistics.median(runs)
    audio_seconds = len(out) / 48000.0
    return {
        "peak_rss_mb": _rss_mb(),
        "workloads": {
            "load": {"latency_ms": _single_ms(load_s)},
            "decode_4frames": {
                "latency_ms": _stats_ms(runs),
                "throughput": {
                    "value": audio_seconds / med if med > 0 else 0.0,
                    "unit": "audio_s/s",
                },
                "fidelity": {"full_output": fid, "streaming_vs_full": stream_diff},
                "output_shape": list(out.shape),
                "audio_seconds": audio_seconds,
            },
        },
        "digests": {"vocoder_out_sha256": _sha256_bytes(out.astype("<f4").tobytes())},
    }


def _worker_engine_load(cfg: dict) -> dict:
    import caramel

    t0 = time.perf_counter()
    engine = caramel.CaramelEngine()
    load_s = time.perf_counter() - t0
    checks = {
        "voices": sorted(engine.voices.keys()) == sorted(caramel.VOICES),
        "base_layers": len(engine.model.base_lm.layers),
        "residual_layers": len(engine.model.residual_lm.layers),
        "vocoder_blocks": len(engine.vocoder.blocks),
        "config_patch_size": int(engine.patch_size),
    }
    return {
        "peak_rss_mb": _rss_mb(),
        "workloads": {
            "engine_init": {
                "latency_ms": _single_ms(load_s),
                "checks": checks,
            }
        },
        "digests": {"engine_checks_sha256": _json_sha256(checks)},
    }


def _worker_web(cfg: dict) -> dict:
    import http.client
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from http.server import ThreadingHTTPServer
    import numpy as np
    import soundfile as sf
    import web

    tmp = Path(tempfile.mkdtemp(prefix="caramel-bench-web-", dir=str(_tmp_root())))
    srv = None
    pool = None
    thread = None
    try:
        sr = 48000
        n_files = 150
        t = np.arange(4800) / sr
        sig = (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        for i in range(n_files):
            p = tmp / f"take_{i:03d}.wav"
            sf.write(str(p), sig, sr, subtype="PCM_16")
            os.utime(p, (1700000000 + i, 1700000000 + i))

        web.OUT_DIR = tmp

        class StubEngine:
            def generate(self, *args, **kwargs):
                return Path("stub.wav"), 2.0, 0.5

        srv = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
        port = srv.server_port
        pool = ThreadPoolExecutor(max_workers=1)
        srv.model = pool
        srv.engine = StubEngine()
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()

        host = f"127.0.0.1:{port}"
        base_headers = {"Host": host}
        post_body = json.dumps({
            "text": "Hello.", "voice": "caramel-2-female", "style": "normal",
            "schedule": "cosine125_180", "steps": 16, "seed": 697, "best_of": 1,
        }).encode("utf-8")
        post_headers = {
            "Host": host,
            "Origin": f"http://{host}",
            "Content-Type": "application/json",
            "Content-Length": str(len(post_body)),
        }

        def request(method: str, path: str, body: bytes | None = None, headers: dict | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            try:
                conn.request(method, path, body=body, headers=headers or base_headers)
                resp = conn.getresponse()
                data = resp.read()
                return resp.status, data
            finally:
                conn.close()

        n_rep = TIMING_REPEATS["web"]
        endpoints = [
            ("get_root", "GET", "/", None, None),
            ("get_list_150", "GET", "/api/list", None, None),
            ("get_audio", "GET", "/generations/take_000.wav", None, None),
            ("post_generate", "POST", "/api/generate", post_body, post_headers),
        ]
        digest_by_endpoint = {}
        workloads = {}
        for name, method, path, body, headers in endpoints:
            for _ in range(2):
                status, data = request(method, path, body, headers)
                if status != 200:
                    raise AssertionError(f"{name}: warmup HTTP {status}")
            first_body = data
            runs = []
            status = 0
            for _ in range(n_rep):
                t0 = time.perf_counter()
                status, data = request(method, path, body, headers)
                runs.append(time.perf_counter() - t0)
                if status != 200 or data != first_body:
                    raise AssertionError(f"{name}: non-deterministic HTTP response")
            digest_by_endpoint[name] = _sha256_bytes(first_body)
            med = statistics.median(runs)
            workloads[name] = {
                "latency_ms": _stats_ms(runs),
                "throughput": {"value": 1.0 / med if med > 0 else 0.0, "unit": "requests/s"},
                "response_bytes": len(first_body),
            }

        # Functional check: a newly added file must show up in /api/list,
        # including through any caching layer.
        extra = tmp / "take_new.wav"
        sf.write(str(extra), sig, sr, subtype="PCM_16")
        os.utime(extra, (1800000000, 1800000000))
        status, data = request("GET", "/api/list")
        items = json.loads(data.decode("utf-8"))["items"] if status == 200 else []
        added_ok = status == 200 and bool(items) and items[0]["name"] == "take_new.wav"

        # Security/validation smoke checks on the real handler.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("POST", "/api/generate", body=post_body, headers={
                "Host": "evil.example", "Origin": "http://evil.example",
                "Content-Type": "application/json", "Content-Length": str(len(post_body)),
            })
            r = conn.getresponse()
            r.read()
            bad_host_status = r.status
        finally:
            conn.close()

        return {
            "peak_rss_mb": _rss_mb(),
            "workloads": workloads,
            "correctness": {
                "invalidation_added_file_visible": added_ok,
                "bad_host_rejected_403": bad_host_status == 403,
                "passed": bool(added_ok and bad_host_status == 403),
            },
            "digests": digest_by_endpoint,
        }
    finally:
        if srv is not None:
            try:
                if thread is not None and thread.is_alive():
                    srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if thread is not None:
            thread.join(timeout=5)
        if pool is not None:
            pool.shutdown(wait=True)
        shutil.rmtree(tmp, ignore_errors=True)


WORKERS = {
    "tokenizer": _worker_tokenizer,
    "schedule": _worker_schedule,
    "master_audio": _worker_master_audio,
    "score_candidates": _worker_score_candidates,
    "vocoder": _worker_vocoder,
    "engine_load": _worker_engine_load,
    "web": _worker_web,
}


def _worker_main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write("internal worker invocation requires <suite> <config.json>\n")
        return 64
    suite = argv[1]
    cfg_path = Path(argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    try:
        result = WORKERS[suite](cfg)
        result["status"] = "ok"
    except Exception as exc:  # pragma: no cover - surfaced to parent JSON
        import traceback

        result = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    Path(cfg["result_path"]).write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return 0 if result.get("status") == "ok" else 1


# ---------------------------------------------------------------------------
# Parent: startup measurements, orchestration, comparison
# ---------------------------------------------------------------------------

def _run_startup() -> dict:
    commands = {
        "import_caramel": [sys.executable, "-c", "import caramel"],
        "import_web": [sys.executable, "-c", "import web"],
        "cli_help": [sys.executable, str(ROOT / "caramel.py"), "--help"],
    }
    workloads = {}
    for name, cmd in commands.items():
        for _ in range(1):
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"{name} warmup failed: {r.stderr[-500:]}")
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            runs.append(time.perf_counter() - t0)
            if r.returncode != 0:
                raise RuntimeError(f"{name} failed: {r.stderr[-500:]}")
        workloads[name] = {"latency_ms": _stats_ms(runs)}
    return {
        "peak_rss_mb": None,
        "workloads": workloads,
        "digests": {},
    }


def _run_worker_suite(suite: str, refs_dir: Path | None, write_refs_dir: Path | None,
                      tmp: Path) -> dict:
    cfg_path = tmp / f"{suite}_cfg.json"
    result_path = tmp / f"{suite}_result.json"
    cfg = {
        "refs_dir": str(refs_dir) if refs_dir else None,
        "write_refs_dir": str(write_refs_dir) if write_refs_dir else None,
        "result_path": str(result_path),
        "seed": SEED,
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_worker", suite, str(cfg_path)],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=SUITE_TIMEOUTS[suite],
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "error": f"timeout after {SUITE_TIMEOUTS[suite]}s",
            "peak_rss_mb": None,
            "workloads": {},
            "digests": {},
        }
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        result = {
            "status": "error",
            "error": f"worker exited {proc.returncode} with no result",
            "stderr": proc.stderr[-2000:],
            "peak_rss_mb": None,
            "workloads": {},
            "digests": {},
        }
    if proc.returncode != 0 and result.get("status") == "ok":
        result["status"] = "error"
        result["error"] = f"worker exited {proc.returncode}"
    return result


def _collect_checks(suites: dict) -> list[dict]:
    checks = []

    def visit(path: str, node):
        if isinstance(node, dict):
            if "passed" in node and isinstance(node.get("passed"), bool):
                detail = {k: v for k, v in node.items() if k != "passed"}
                checks.append({"check": path, "passed": node["passed"], "detail": detail})
            for k, v in node.items():
                if k in ("passed", "tolerance"):
                    continue
                visit(f"{path}.{k}" if path else k, v)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                visit(f"{path}[{i}]", v)

    for sname, sdata in suites.items():
        if sname == "startup":
            continue
        if sdata.get("status") == "error":
            checks.append({"check": f"{sname}.status", "passed": False, "detail": {"error": sdata.get("error")}})
            continue
        for wname, wdata in sdata.get("workloads", {}).items():
            visit(f"{sname}.{wname}.fidelity", wdata.get("fidelity"))
            visit(f"{sname}.{wname}.correctness", wdata.get("correctness"))
            visit(f"{sname}.{wname}.checks", wdata.get("checks"))
        visit(f"{sname}.correctness", sdata.get("correctness"))
    return checks


def _compare_digests(ref_digests: dict, cur_digests: dict) -> list[dict]:
    checks = []
    keys = sorted(set(ref_digests) | set(cur_digests))
    for suite in keys:
        r = ref_digests.get(suite, {})
        c = cur_digests.get(suite, {})
        for key in sorted(set(r) | set(c)):
            rv = r.get(key)
            cv = c.get(key)
            checks.append({
                "check": f"digest.{suite}.{key}",
                "passed": rv == cv,
                "detail": {"baseline": rv, "current": cv},
            })
    return checks


def _extract_metrics(doc: dict) -> dict:
    out = {}
    for sname, sdata in doc.get("suites", {}).items():
        rss = sdata.get("peak_rss_mb")
        if isinstance(rss, (int, float)):
            out[f"{sname}.peak_rss_mb"] = {
                "value": float(rss), "unit": "MiB", "direction": "lower",
            }
        for wname, wdata in sdata.get("workloads", {}).items():
            lat = wdata.get("latency_ms") or {}
            for stat in ("median", "min", "max"):
                if isinstance(lat.get(stat), (int, float)):
                    out[f"{sname}.{wname}.latency_ms.{stat}"] = {
                        "value": float(lat[stat]), "unit": "ms", "direction": "lower",
                    }
            tp = wdata.get("throughput") or {}
            if isinstance(tp.get("value"), (int, float)):
                out[f"{sname}.{wname}.throughput"] = {
                    "value": float(tp["value"]), "unit": tp.get("unit", ""), "direction": "higher",
                }
    return out


def _build_comparison(base_doc: dict, current_doc: dict, source: str) -> dict:
    base_m = _extract_metrics(base_doc)
    cur_m = _extract_metrics(current_doc)
    metrics = {}
    for key in sorted(set(base_m) | set(cur_m)):
        b = base_m.get(key)
        c = cur_m.get(key)
        entry = {"baseline": b, "current": c}
        if b and c and b["unit"] == c["unit"]:
            bv, cv = b["value"], c["value"]
            entry["delta"] = cv - bv
            entry["pct_change"] = ((cv - bv) / bv * 100.0) if bv != 0 else None
            if b["direction"] == "lower":
                entry["improved"] = cv < bv
                entry["regressed"] = cv > bv
            else:
                entry["improved"] = cv > bv
                entry["regressed"] = cv < bv
            entry["direction"] = b["direction"]
        metrics[key] = entry
    return {"source": source, "metrics": metrics}


def _metadata() -> dict:
    def memory_info() -> dict:
        vals = {}
        if sys.platform.startswith("linux"):
            try:
                for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    k, v = line.split(":", 1)
                    if k in ("MemTotal", "MemAvailable", "SwapTotal"):
                        vals[k] = round(int(v.strip().split()[0]) / 1024 / 1024, 3)
            except Exception:
                vals = {}
        if vals:
            return {
                "mem_total_gib": vals.get("MemTotal"),
                "mem_available_gib": vals.get("MemAvailable"),
                "swap_total_gib": vals.get("SwapTotal"),
            }
        try:
            import psutil
            vm = psutil.virtual_memory()
            sm = psutil.swap_memory()
            return {
                "mem_total_gib": round(vm.total / 1024 ** 3, 3),
                "mem_available_gib": round(vm.available / 1024 ** 3, 3),
                "swap_total_gib": round(sm.total / 1024 ** 3, 3),
            }
        except Exception:
            pass
        if sys.platform == "win32":
            try:
                import ctypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    return {
                        "mem_total_gib": round(stat.ullTotalPhys / 1024 ** 3, 3),
                        "mem_available_gib": round(stat.ullAvailPhys / 1024 ** 3, 3),
                        "swap_total_gib": None,
                    }
            except Exception:
                pass
        return {"mem_total_gib": None, "mem_available_gib": None, "swap_total_gib": None}

    cpu_model = None
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    if not cpu_model:
        if sys.platform == "win32":
            cpu_model = os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None
        else:
            cpu_model = platform.processor() or platform.machine() or None

    packages = {}
    for name in ("mlx", "mlx-cpu", "tokenizers", "numpy", "scipy", "soundfile",
                 "pyloudnorm", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    ffmpeg = shutil.which("ffmpeg")
    ffmpeg_version = None
    if ffmpeg:
        try:
            r = subprocess.run(
                [ffmpeg, "-version"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=10,
            )
            ffmpeg_version = (r.stdout or r.stderr).splitlines()[0].strip()
        except Exception:
            pass

    def git(args: list[str]) -> str | None:
        try:
            r = subprocess.run(
                ["git", "-C", str(ROOT)] + args, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=10,
            )
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None

    dirty = bool(git(["status", "--porcelain", "--untracked-files=no"]))
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu": {"model": cpu_model, "logical_cpus": os.cpu_count()},
        "memory": memory_info(),
        "gpu": {
            "nvidia_devices": sorted(str(p) for p in Path("/dev").glob("nvidia*")) if Path("/dev").is_dir() else [],
        },
        "ffmpeg": {"path": ffmpeg, "version": ffmpeg_version},
        "packages": packages,
        "git": {
            "commit": git(["rev-parse", "HEAD"]),
            "tracked_dirty": dirty,
        },
    }


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Caramel-2 deterministic benchmark harness")
    parser.add_argument("--out", type=Path, help="Write machine-readable JSON result here")
    parser.add_argument("--compare", type=Path, help="Baseline/previous result JSON to compare against")
    parser.add_argument("--embed-baseline", action="store_true", help="Embed full --compare document")
    parser.add_argument("--refs", type=Path, default=DEFAULT_REFS, help="Reference output directory")
    parser.add_argument("--write-refs", type=Path, help="Write reference arrays and digests to this directory")
    parser.add_argument("--suites", default="all", help="Comma-separated suite list or 'all'")
    args = parser.parse_args(argv)

    if args.suites == "all":
        suites_to_run = list(ALL_SUITES)
    else:
        suites_to_run = [s.strip() for s in args.suites.split(",") if s.strip()]
        unknown = [s for s in suites_to_run if s not in ALL_SUITES]
        if unknown:
            parser.error(f"unknown suites: {unknown}")

    refs_dir = args.refs if args.refs and args.refs.is_dir() else None
    write_refs_dir = args.write_refs
    if write_refs_dir:
        write_refs_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "schema": 1,
        "harness": "bench.py",
        "harness_sha256": _sha256_bytes(Path(__file__).read_bytes()),
        "metadata": _metadata(),
        "benchmark_config": {
            "seed": SEED,
            "suites": suites_to_run,
            "timing_repeats": TIMING_REPEATS,
            "tolerances": TOLERANCES,
            "refs_dir": str(args.refs),
            "refs_used": bool(refs_dir),
        },
        "suites": {},
    }

    tmp = Path(tempfile.mkdtemp(prefix="caramel-bench-", dir=str(_tmp_root())))
    all_digests = {}
    try:
        for suite in suites_to_run:
            sys.stderr.write(f"[bench] running {suite}...\n")
            sys.stderr.flush()
            if suite == "startup":
                sdata = _run_startup()
                sdata["status"] = "ok"
                sdata["peak_rss_mb"] = None
            else:
                sdata = _run_worker_suite(suite, refs_dir, write_refs_dir, tmp)
            result["suites"][suite] = sdata
            all_digests[suite] = sdata.get("digests", {})
            status = sdata.get("status")
            if status == "ok":
                sys.stderr.write(f"[bench] {suite} done\n")
            else:
                sys.stderr.write(f"[bench] {suite} FAILED: {sdata.get('error')}\n")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    result["digests"] = all_digests

    # Write digest reference file for exact-output checks on later runs.
    if write_refs_dir is not None:
        (write_refs_dir / "digests.json").write_text(
            json.dumps(all_digests, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # Reference exact checks (tokenizer ids, score indices, web response bytes).
    checks = _collect_checks(result["suites"])
    ref_digests_path = (refs_dir / "digests.json") if refs_dir else None
    if ref_digests_path is not None and ref_digests_path.is_file():
        ref_digests = json.loads(ref_digests_path.read_text(encoding="utf-8"))
        checks.extend(_compare_digests(ref_digests, all_digests))
    elif write_refs_dir is not None:
        # Baseline run: arrays are the reference; exact digests were just saved.
        pass
    else:
        checks.append({
            "check": "reference_digests_present",
            "passed": False,
            "detail": {"refs_dir": str(args.refs), "reason": "missing reference outputs"},
        })

    errors = [s for s, d in result["suites"].items() if d.get("status") != "ok"]
    all_passed = not errors and all(c["passed"] for c in checks)
    result["fidelity"] = {
        "all_passed": all_passed,
        "errors": errors,
        "checks": checks,
        "baseline_created": bool(write_refs_dir is not None and refs_dir is None),
    }

    if args.compare is not None:
        base_doc = json.loads(args.compare.read_text(encoding="utf-8"))
        result["comparison"] = _build_comparison(base_doc, result, str(args.compare))
        result["comparison"]["fidelity_all_passed"] = all_passed
        if args.embed_baseline:
            result["baseline_full"] = base_doc

    _write_json(args.out, result)

    sys.stderr.write(
        f"[bench] fidelity: {'PASS' if all_passed else 'FAIL'} "
        f"({sum(1 for c in checks if c['passed'])}/{len(checks)} checks), "
        f"errors={errors}\n"
    )
    if args.out is None:
        pass
    else:
        sys.stderr.write(f"[bench] wrote {args.out}\n")
    return 0 if all_passed else 2


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "_worker":
        raise SystemExit(_worker_main(sys.argv[1:]))
    raise SystemExit(_main(sys.argv[1:]))
