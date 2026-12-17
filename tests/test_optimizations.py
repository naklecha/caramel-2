# SPDX-License-Identifier: Apache-2.0
"""Lightweight unit and smoke checks for the fork's performance changes."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import caramel  # noqa: E402
import web  # noqa: E402


class LazyImportTests(unittest.TestCase):
    def test_import_caramel_avoids_heavy_modules(self):
        code = (
            "import sys, caramel\n"
            "heavy = ('scipy', 'pyloudnorm', 'soundfile', 'tokenizers')\n"
            "loaded = [name for name in heavy if name in sys.modules]\n"
            "assert not loaded, loaded\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_master_audio_silence_shortcut(self):
        sig = np.zeros(2048, dtype=np.float32)
        out = caramel._master_audio(sig, rate=48000)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, sig.shape)
        np.testing.assert_array_equal(out, sig)


class ScheduleTests(unittest.TestCase):
    def test_guidance_schedule_contract(self):
        for name in caramel.SCHEDULES:
            t_span, w, zero = caramel._guidance_schedule(16, name)
            self.assertEqual(t_span.shape, (17,))
            self.assertEqual(w.shape, (16,))
            self.assertEqual(t_span.dtype, np.float32)
            self.assertEqual(w.dtype, np.float32)
            self.assertGreaterEqual(zero, 1)
            self.assertTrue(np.isfinite(t_span).all())
            self.assertTrue(np.isfinite(w).all())
            self.assertAlmostEqual(float(t_span[0]), 1.0, places=5)
            self.assertAlmostEqual(float(t_span[-1]), 0.0, places=5)
            self.assertEqual(float(w[0]), 0.0)
            kind, lo, hi = caramel.SCHEDULES[name]
            if kind == "flat":
                self.assertAlmostEqual(float(w[-1]), lo, places=5)
            else:
                self.assertAlmostEqual(float(w[-1]), hi, places=4)

    def test_batched_sin_embeddings_match_scalar(self):
        dummy = SimpleNamespace(hidden=16)
        dummy._sin_freqs = lambda: caramel.FlowEstimator._sin_freqs(dummy)
        dummy._sin_emb = lambda val: caramel.FlowEstimator._sin_emb(dummy, val)
        dummy._sin_emb_batch = lambda vals: caramel.FlowEstimator._sin_emb_batch(dummy, vals)

        self.assertIs(dummy._sin_freqs(), dummy._sin_freqs())
        vals = np.array([0.0, 0.125, 0.5, 1.0], dtype=np.float32)
        batch = dummy._sin_emb_batch(vals)
        self.assertEqual(tuple(batch.shape), (len(vals), 16))
        for i, val in enumerate(vals):
            scalar = dummy._sin_emb(float(val))
            np.testing.assert_array_equal(
                np.array(batch[i].astype(caramel.mx.float32)),
                np.array(scalar[0].astype(caramel.mx.float32)),
            )

    def test_time_table_batches_mlp_calls(self):
        hidden = 8
        t_span = np.linspace(1.0, 0.0, 17, dtype=np.float32)
        dummy = SimpleNamespace(hidden=hidden)
        dummy._sin_freqs = lambda: caramel.FlowEstimator._sin_freqs(dummy)
        dummy._sin_emb = lambda val: caramel.FlowEstimator._sin_emb(dummy, val)
        dummy._sin_emb_batch = lambda vals: caramel.FlowEstimator._sin_emb_batch(dummy, vals)

        calls = {"time": [], "delta": []}

        def time_mlp(x):
            calls["time"].append(tuple(x.shape))
            return caramel.mx.zeros((x.shape[0], hidden), dtype=caramel.mx.float32) + 2.0

        def delta_time_mlp(x):
            calls["delta"].append(tuple(x.shape))
            return caramel.mx.zeros((x.shape[0], hidden), dtype=caramel.mx.float32) + 1.0

        dummy.time_mlp = time_mlp
        dummy.delta_time_mlp = delta_time_mlp
        table = caramel.FlowEstimator.time_table(dummy, t_span)
        self.assertEqual(tuple(table.shape), (16, 1, 1, hidden))
        self.assertEqual(calls["delta"], [(1, hidden)])
        self.assertEqual(calls["time"], [(16, hidden)])
        np.testing.assert_allclose(
            np.array(table.astype(caramel.mx.float32)), 3.0, rtol=0, atol=1e-6
        )


class ScoreTests(unittest.TestCase):
    def test_next_fast_len(self):
        self.assertEqual(caramel._next_fast_len(1), 1)
        self.assertEqual(caramel._next_fast_len(7), 8)
        self.assertEqual(caramel._next_fast_len(11), 12)
        self.assertEqual(caramel._next_fast_len(2178), 2187)
        for n in range(1, 400):
            m = caramel._next_fast_len(n)
            self.assertGreaterEqual(m, n)
            rem = m
            for p in (2, 3, 5):
                while rem % p == 0:
                    rem //= p
            self.assertEqual(rem, 1)
            for smaller in range(n, m):
                rem2 = smaller
                for p in (2, 3, 5):
                    while rem2 % p == 0:
                        rem2 //= p
                self.assertNotEqual(rem2, 1)

    def test_single_candidate_returns_zero(self):
        self.assertEqual(
            caramel._score_candidates([(np.zeros((1, 4, 8), np.float32),
                                        np.zeros(5760, np.float32), True)],
                                      np.zeros((4, 8), np.float32)),
            0,
        )

    def test_reference_selection_indices_unchanged(self):
        from bench import _score_case

        ref_indices = np.load(ROOT / "benchmarks" / "refs" / "score_indices.npy")
        for i, seed in enumerate((101, 202, 303)):
            candidates, ref = _score_case(seed)
            idx = int(caramel._score_candidates(candidates, ref))
            self.assertEqual(idx, int(ref_indices[i]), f"seed {seed}")


class FfmpegPipelineTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_pipelined_opus_roundtrip_matches_sequential(self):
        sr = 48000
        t = np.arange(int(0.25 * sr)) / sr
        pcm = (0.2 * np.sin(2 * math.pi * 180 * t)).astype("<f4").tobytes()
        ffmpeg = shutil.which("ffmpeg")
        fmt = ["-f", "f32le", "-ar", str(sr), "-ac", "1"]
        ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]

        enc_cmd = ff + fmt + [
            "-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
            "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-",
        ]
        dec_cmd = ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"]
        enc = subprocess.check_output(enc_cmd, input=pcm)
        expected = subprocess.check_output(dec_cmd, input=enc)
        actual = caramel._ffmpeg_opus_roundtrip(ff, fmt, pcm)
        self.assertEqual(actual, expected)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_master_audio_fidelity_smoke(self):
        sr = 48000
        rng = np.random.default_rng(7)
        t = np.arange(int(0.25 * sr)) / sr
        sig = (0.2 * np.sin(2 * math.pi * 150 * t) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
        out = caramel._master_audio(sig, rate=sr)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, sig.shape)
        self.assertTrue(np.isfinite(out).all())
        ceiling = 10.0 ** (-1.35 / 20.0)
        self.assertLessEqual(float(np.max(np.abs(out))), ceiling + 1e-5)


class WebTests(unittest.TestCase):
    def test_list_generations_cache_invalidates(self):
        import soundfile as sf

        base = Path("/tmp/opencode") if Path("/tmp/opencode").is_dir() else None
        old_out = web.OUT_DIR
        with tempfile.TemporaryDirectory(prefix="caramel-test-web-", dir=str(base) if base else None) as td:
            out_dir = Path(td)
            web.OUT_DIR = out_dir
            try:
                sr = 48000
                t = np.arange(int(0.05 * sr)) / sr
                sig = (0.05 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
                p1 = out_dir / "take_000.wav"
                sf.write(str(p1), sig, sr, subtype="PCM_16")
                os.utime(p1, (1700000000, 1700000000))
                first = web._list_generations()
                self.assertEqual([x["name"] for x in first], ["take_000.wav"])
                self.assertAlmostEqual(first[0]["duration"], 0.05, places=3)
                self.assertEqual(web._list_generations(), first)

                p2 = out_dir / "take_001.wav"
                sf.write(str(p2), sig, sr, subtype="PCM_16")
                os.utime(p2, (1800000000, 1800000000))
                names = [x["name"] for x in web._list_generations()]
                self.assertEqual(names, ["take_001.wav", "take_000.wav"])

                p2.unlink()
                names = [x["name"] for x in web._list_generations()]
                self.assertEqual(names, ["take_000.wav"])

                # Same path replaced with a different duration must refresh the cache.
                longer = np.concatenate([sig, sig])
                sf.write(str(p1), longer, sr, subtype="PCM_16")
                os.utime(p1, (1900000000, 1900000000))
                updated = web._list_generations()
                self.assertEqual(len(updated), 1)
                self.assertAlmostEqual(updated[0]["duration"], 0.10, places=3)
            finally:
                web.OUT_DIR = old_out
                with web._DURATION_CACHE_LOCK:
                    for key in [k for k in web._DURATION_CACHE if k[0] == str(out_dir)]:
                        del web._DURATION_CACHE[key]


if __name__ == "__main__":
    unittest.main()
