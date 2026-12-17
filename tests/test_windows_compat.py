# SPDX-License-Identifier: Apache-2.0
"""Simulated-Windows compatibility checks that need neither MLX nor model weights."""

from __future__ import annotations

import http.client
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import caramel  # noqa: E402

_MISSING = object()


class simulated_windows:
    """Context manager that hides MLX and pretends to run on Windows."""

    def __enter__(self):
        self.old_platform = sys.platform
        self.old_mlx = sys.modules.get("mlx", _MISSING)
        self.old_mlx_core = sys.modules.get("mlx.core", _MISSING)
        self.old_env = os.environ.get("CARAMEL_BACKEND", _MISSING)
        sys.platform = "win32"
        sys.modules["mlx"] = None
        sys.modules["mlx.core"] = None
        return self

    def __exit__(self, exc_type, exc, tb):
        sys.platform = self.old_platform
        for name, old in (("mlx", self.old_mlx), ("mlx.core", self.old_mlx_core)):
            if old is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        if self.old_env is _MISSING:
            os.environ.pop("CARAMEL_BACKEND", None)
        else:
            os.environ["CARAMEL_BACKEND"] = self.old_env
        return False


class BackendSelectionWindowsTests(unittest.TestCase):
    def test_auto_selects_torch_when_mlx_is_unavailable(self):
        with simulated_windows():
            os.environ.pop("CARAMEL_BACKEND", None)
            self.assertEqual(caramel.resolve_backend("auto"), "torch")
            self.assertEqual(caramel.resolve_backend(None), "torch")
            self.assertEqual(caramel.resolve_backend("torch"), "torch")
            os.environ["CARAMEL_BACKEND"] = "torch"
            self.assertEqual(caramel.resolve_backend("auto"), "torch")
            with self.assertRaises(ValueError):
                caramel.resolve_backend("bogus")

    def test_help_does_not_import_mlx_torch_or_heavy_modules(self):
        code = textwrap.dedent(
            """
            import importlib.abc
            import runpy
            import sys
            import time

            class Blocker(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split(".")[0] in ("mlx", "torch"):
                        raise AssertionError("eagerly imported " + fullname)
                    return None

            sys.meta_path.insert(0, Blocker())
            sys.platform = "win32"
            sys.argv = ["caramel.py", "--help"]
            t0 = time.perf_counter()
            try:
                runpy.run_path("caramel.py", run_name="__main__")
            except SystemExit as exc:
                assert exc.code in (0, None), exc.code
            elapsed = time.perf_counter() - t0
            heavy = ("mlx", "torch", "scipy", "pyloudnorm", "soundfile", "tokenizers")
            loaded = [name for name in heavy if name in sys.modules]
            assert not loaded, loaded
            print(f"elapsed={elapsed:.6f}")
            """
        )
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        line = r.stdout.strip().splitlines()[-1]
        self.assertTrue(line.startswith("elapsed="), r.stdout)
        elapsed = float(line.split("=", 1)[1])
        self.assertLess(elapsed, 5.0)

    def test_web_import_does_not_import_mlx_or_torch_on_simulated_windows(self):
        code = textwrap.dedent(
            """
            import importlib.abc
            import sys

            class Blocker(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split(".")[0] in ("mlx", "torch"):
                        raise AssertionError("eagerly imported " + fullname)
                    return None

            sys.meta_path.insert(0, Blocker())
            sys.platform = "win32"
            import caramel
            import web
            assert "mlx" not in sys.modules and "torch" not in sys.modules
            print("ok")
            """
        )
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "ok")


class MasterAudioWindowsTests(unittest.TestCase):
    def _preload_audio_deps(self):
        # On Linux, faking sys.platform="win32" makes scipy's sysconfig lookup
        # look for a Windows build config; import lazily inside caramel first.
        import pyloudnorm  # noqa: F401
        from scipy import ndimage, signal  # noqa: F401

    def _signal(self):
        sr = 48000
        t = np.arange(int(0.25 * sr)) / sr
        return (0.2 * np.sin(2 * math.pi * 150 * t)).astype(np.float32), sr

    def test_missing_ffmpeg_error_has_windows_guidance(self):
        self._preload_audio_deps()
        sig, sr = self._signal()
        with simulated_windows(), mock.patch.object(caramel.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                caramel._master_audio(sig, rate=sr)
        msg = str(ctx.exception)
        self.assertIn("ffmpeg", msg.lower())
        self.assertIn("PATH", msg)
        self.assertIn("winget install Gyan.FFmpeg", msg)
        self.assertIn("libopus", msg)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_master_audio_works_with_simulated_windows(self):
        self._preload_audio_deps()
        ffmpeg_path = shutil.which("ffmpeg")
        sig, sr = self._signal()
        # shutil.which itself uses Windows-only _winapi under a faked platform on Linux.
        with simulated_windows(), mock.patch.object(caramel.shutil, "which", return_value=ffmpeg_path):
            out = caramel._master_audio(sig, rate=sr)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, sig.shape)
        self.assertTrue(np.isfinite(out).all())


class WebWindowsTests(unittest.TestCase):
    def test_api_list_and_wav_serving_with_simulated_windows(self):
        import soundfile as sf
        import web

        base = Path("/tmp/opencode") if Path("/tmp/opencode").is_dir() else None
        old_out = web.OUT_DIR
        with tempfile.TemporaryDirectory(
            prefix="caramel-win-web-", dir=str(base) if base else None
        ) as td:
            out_dir = Path(td)
            sr = 48000
            t = np.arange(int(0.05 * sr)) / sr
            sig = (0.05 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
            p = out_dir / "take_000.wav"
            sf.write(str(p), sig, sr, subtype="PCM_16")
            os.utime(p, (1700000000, 1700000000))
            web.OUT_DIR = out_dir
            with simulated_windows(), mock.patch.object(
                web.sf, "info", return_value=SimpleNamespace(duration=0.05)
            ):
                srv = web.CaramelHTTPServer(("127.0.0.1", 0), web.Handler)
                thread = threading.Thread(target=srv.serve_forever, daemon=True)
                thread.start()
                try:
                    host = f"127.0.0.1:{srv.server_port}"

                    def request(path):
                        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
                        try:
                            conn.request("GET", path, headers={"Host": host})
                            resp = conn.getresponse()
                            return resp.status, resp.read()
                        finally:
                            conn.close()

                    status, body = request("/api/list")
                    self.assertEqual(status, 200)
                    items = json.loads(body.decode("utf-8"))["items"]
                    self.assertEqual([x["name"] for x in items], ["take_000.wav"])
                    self.assertAlmostEqual(items[0]["duration"], 0.05, places=3)

                    # A backslash in an encoded Windows-style path must still resolve to the basename.
                    status, body = request("/generations/..%5Ctake_000.wav")
                    self.assertEqual(status, 200)
                    self.assertEqual(body, p.read_bytes())

                    status, _ = request("/generations/..%2F..%2Fsecret.txt")
                    self.assertEqual(status, 404)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thread.join(timeout=5)
            web.OUT_DIR = old_out
            with web._DURATION_CACHE_LOCK:
                for key in [k for k in web._DURATION_CACHE if k[0] == str(out_dir)]:
                    del web._DURATION_CACHE[key]


class BenchWindowsTests(unittest.TestCase):
    def test_bench_import_and_metadata_without_resource_or_proc(self):
        code = textwrap.dedent(
            f"""
            import importlib.abc
            import pathlib
            import shutil
            import sys

            class BlockResource(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "resource":
                        raise ImportError("resource blocked for Windows simulation")
                    return None

            sys.meta_path.insert(0, BlockResource())
            sys.platform = "win32"
            # On Linux a faked win32 platform breaks shutil.which's _winapi lookup;
            # this test only exercises resource/proc fallbacks.
            shutil.which = lambda *args, **kwargs: None
            orig_read_text = pathlib.Path.read_text
            def guarded_read_text(self, *args, **kwargs):
                if str(self).replace("\\\\", "/").startswith("/proc"):
                    raise FileNotFoundError(str(self))
                return orig_read_text(self, *args, **kwargs)
            pathlib.Path.read_text = guarded_read_text
            sys.path.insert(0, {str(ROOT)!r})
            import bench
            scratch = [0] * 10000
            rss = bench._rss_mb()
            meta = bench._metadata()
            assert isinstance(rss, (int, float)) and rss >= 0, rss
            assert isinstance(meta.get("memory"), dict), meta
            assert set(meta["memory"]) == {{"mem_total_gib", "mem_available_gib", "swap_total_gib"}}, meta["memory"]
            assert meta["cpu"]["logical_cpus"] is not None
            print("ok", rss)
            """
        )
        r = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.strip().startswith("ok "))


if __name__ == "__main__":
    unittest.main()
