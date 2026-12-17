# Modified 2026-12-17 by caramel-2-recomped contributors (fork of
# naklecha/caramel-2, base commit f44268ee688ffb1d857c65905e0e35a5e5dd30f8):
#   - lazy-import scipy/pyloudnorm/soundfile/tokenizers to reduce cold start time
#   - batch time_table sin embeddings / MLP call
#   - pipeline ffmpeg Opus encode/decode subprocesses
#   - use minimal fast FFT length for candidate autocorrelation
#   - make MLX backend lazy and add an optional PyTorch backend selector
#   - cross-platform ffmpeg/PATH/encoding hardening for native Windows

"""Caramel-2: text to speech on Apple Silicon (MLX) or CPU/CUDA (PyTorch)."""

import argparse
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT if (ROOT / "model.safetensors").exists() else ROOT / "weights"
OUT_DIR = ROOT / "generations"
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}
SAMPLE_RATE = 48000

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")

BACKENDS = ("auto", "mlx", "torch")
DEVICES = ("auto", "cpu", "cuda")
DTYPES = ("fp32", "bf16")


# ---------------------------------------------------------------------------
# Backend selection (lazy: importing caramel never imports mlx or torch)
# ---------------------------------------------------------------------------

def resolve_backend(backend: Optional[str] = None) -> str:
    value = backend if backend is not None else os.environ.get("CARAMEL_BACKEND", "auto")
    value = str(value).strip().lower() or "auto"
    if value not in BACKENDS:
        raise ValueError(f"Unknown backend {value!r}. Choose from: {', '.join(BACKENDS)}")
    if value != "auto":
        return value
    try:
        import mlx.core  # noqa: F401
        return "mlx"
    except Exception:
        return "torch"


def resolve_device(device: Optional[str] = "auto") -> str:
    value = "auto" if device is None else str(device).strip().lower()
    if value not in DEVICES:
        raise ValueError(f"Unknown device {value!r}. Choose from: {', '.join(DEVICES)}")
    if value != "auto":
        return value
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# Lazy compatibility exports for code/tests that reached into caramel.* for MLX classes.
_MLX_EXPORTS = frozenset({
    "mx", "nn", "RotaryTable", "Attention", "SwiGLU", "TransformerBlock", "TransformerStack",
    "BottleneckQuantizer", "PatchEncoder", "TimeMLP", "FlowEstimator", "CaramelAcousticModel",
    "CaramelVocoder", "MLXEngine", "_rotate_half", "_apply_rope", "_snake", "_cconv",
})


def __getattr__(name: str):
    if name in _MLX_EXPORTS:
        mod = importlib.import_module("caramel_mlx")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CaramelTokenizer:
    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


# ---------------------------------------------------------------------------
# Output Voice Conditioning & Loudness Mastering
# ---------------------------------------------------------------------------

def _ffmpeg_hint() -> str:
    if sys.platform == "win32":
        return (
            "Install ffmpeg with libopus (for example: winget install Gyan.FFmpeg), "
            "open a new terminal so PATH is refreshed, and confirm `ffmpeg -encoders` lists libopus."
        )
    if sys.platform == "darwin":
        return "Install ffmpeg with libopus (for example: brew install ffmpeg)."
    return "Install ffmpeg with libopus using your package manager and make sure ffmpeg is on PATH."


def _find_ffmpeg(required: bool = True) -> Optional[str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg and sys.platform == "darwin":
        for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
            if Path(candidate).is_file():
                ffmpeg = candidate
                break
    if not ffmpeg and required:
        raise RuntimeError(f"ffmpeg was not found on PATH. {_ffmpeg_hint()}")
    return ffmpeg


def _write_all(stream, data: bytes) -> None:
    view = memoryview(data)
    while len(view):
        n = stream.write(view)
        if not n:
            raise OSError("short write to ffmpeg stdin")
        view = view[n:]


def _ffmpeg_opus_roundtrip(ff: List[str], fmt: List[str], pcm: bytes) -> bytes:
    """Encode raw f32le PCM with libopus and decode it back, overlapping both ffmpeg processes.

    Uses separate explicit pipes and drains stdin/stdout/stderr on dedicated threads so
    small Windows anonymous pipe buffers cannot deadlock the encoder/decoder pipeline.
    """
    import threading

    enc_cmd = ff + fmt + ["-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
                          "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-"]
    dec_cmd = ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"]
    encoder = subprocess.Popen(
        enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        shell=False, bufsize=0,
    )
    try:
        decoder = subprocess.Popen(
            dec_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            shell=False, bufsize=0,
        )
    except BaseException:
        try:
            encoder.kill()
        except OSError:
            pass
        encoder.wait()
        for stream in (encoder.stdin, encoder.stdout, encoder.stderr):
            try:
                stream.close()
            except Exception:
                pass
        raise

    decoded_chunks: List[bytes] = []
    enc_err_chunks: List[bytes] = []
    dec_err_chunks: List[bytes] = []
    errors: List[Tuple[str, BaseException]] = []
    closed = set()

    def _close(name, stream):
        if name in closed:
            return
        closed.add(name)
        try:
            stream.close()
        except Exception:
            pass

    def _drain(stream, chunks, label):
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        except Exception as exc:
            errors.append((label, exc))

    def _feed():
        try:
            _write_all(encoder.stdin, pcm)
        except (BrokenPipeError, OSError) as exc:
            if not isinstance(exc, BrokenPipeError):
                errors.append(("pcm writer", exc))
        except Exception as exc:
            errors.append(("pcm writer", exc))
        finally:
            _close("enc.in", encoder.stdin)

    def _pump():
        try:
            while True:
                chunk = encoder.stdout.read(65536)
                if not chunk:
                    break
                _write_all(decoder.stdin, chunk)
        except (BrokenPipeError, OSError) as exc:
            if not isinstance(exc, BrokenPipeError):
                errors.append(("encoder->decoder pump", exc))
            # Decoder exited early: keep draining the encoder so it can exit cleanly.
            try:
                while encoder.stdout.read(65536):
                    pass
            except Exception:
                pass
        except Exception as exc:
            errors.append(("encoder->decoder pump", exc))
        finally:
            _close("dec.in", decoder.stdin)

    threads = [
        threading.Thread(target=_feed, name="caramel-ffmpeg-feed", daemon=False),
        threading.Thread(target=_pump, name="caramel-ffmpeg-pump", daemon=False),
        threading.Thread(target=_drain, args=(decoder.stdout, decoded_chunks, "decoder stdout"), daemon=False),
        threading.Thread(target=_drain, args=(encoder.stderr, enc_err_chunks, "encoder stderr"), daemon=False),
        threading.Thread(target=_drain, args=(decoder.stderr, dec_err_chunks, "decoder stderr"), daemon=False),
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        encoder.wait()
        decoder.wait()
    finally:
        for proc in (encoder, decoder):
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        for name, stream in (
            ("enc.in", encoder.stdin), ("enc.out", encoder.stdout), ("enc.err", encoder.stderr),
            ("dec.in", decoder.stdin), ("dec.out", decoder.stdout), ("dec.err", decoder.stderr),
        ):
            _close(name, stream)

    enc_err = b"".join(enc_err_chunks)
    dec_err = b"".join(dec_err_chunks)
    if encoder.returncode != 0 or decoder.returncode != 0 or errors:
        err = enc_err + dec_err
        if errors:
            err += repr(errors).encode("utf-8", "replace")
        raise subprocess.CalledProcessError(
            encoder.returncode or decoder.returncode or 1,
            enc_cmd if encoder.returncode else dec_cmd,
            output=b"".join(decoded_chunks), stderr=err,
        )
    return b"".join(decoded_chunks)


def _master_audio(audio: np.ndarray, rate: int = SAMPLE_RATE, target_lufs: float = -16.0) -> np.ndarray:
    import pyloudnorm as pyln
    from scipy import ndimage, signal

    x = np.asarray(audio, dtype=np.float64)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz + subtle +1 dB presence at 2.7 kHz (Q = 0.8)
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter([1.0 + alpha * a, mid, 1.0 - alpha * a],
                       [1.0 + alpha / a, mid, 1.0 - alpha / a], y)

    # Output voice conditioning
    ffmpeg = _find_ffmpeg()
    scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    dec = _ffmpeg_opus_roundtrip(ff, fmt, (y * scale).astype("<f4").tobytes())
    y = np.frombuffer(dec, "<f4").astype(np.float64)[:len(y)] / scale

    # Single-gain -16 LUFS normalization with smooth transient true-peak limiter (preserves natural dynamics)
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if not np.isfinite(after) or not np.isfinite(before) or before <= -55.0 or gain >= 24.0 or (target_lufs - after) < 0.06:
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# High-Level Caramel-2 Engine (shared between MLX and PyTorch backends)
# ---------------------------------------------------------------------------

def _guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def _next_fast_len(n: int) -> int:
    """Smallest 2^a * 3^b * 5^c integer >= n (fast sizes for pocketfft)."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            if p < best:
                best = p
            p35 *= 3
        p5 *= 5
    return best


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int = SAMPLE_RATE) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    from scipy import signal

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop = int(0.030 * sr), int(0.010 * sr)
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)
    # Circular autocorrelation equals linear autocorrelation for lags < lag_hi
    # when nfft >= win + lag_hi (no wrap-around), so 4096 is unnecessarily large.
    nfft = _next_fast_len(win + lag_hi)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & demonic/creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0]))
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


class CaramelEngine:
    def __init__(self, weights_dir: Path = WEIGHTS, backend: Optional[str] = None,
                 device: str = "auto", dtype: Optional[str] = None):
        self.backend_name = resolve_backend(backend)
        self.weights_dir = Path(weights_dir)
        self.cfg = json.loads((self.weights_dir / "config.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.tokenizer = CaramelTokenizer(self.weights_dir / "tokenizer.json")

        if self.backend_name == "mlx":
            if device not in (None, "auto") or dtype not in (None, "auto"):
                raise ValueError("--device and --dtype are only supported with the torch backend")
            try:
                mod = importlib.import_module("caramel_mlx")
            except Exception as exc:
                raise RuntimeError(
                    "The MLX backend requires the 'mlx' package. Install requirements.txt on Apple "
                    "Silicon, use --backend torch on Windows/Linux/CUDA, or install mlx-cpu on Linux."
                ) from exc
            self._impl = mod.MLXEngine(self.weights_dir, self.cfg, self.tokenizer)
        else:
            try:
                mod = importlib.import_module("caramel_torch")
            except ImportError as exc:
                raise RuntimeError(
                    "The PyTorch backend requires 'torch' and 'safetensors'. "
                    "Install requirements-windows.txt (or pip install torch safetensors) and retry."
                ) from exc
            self._impl = mod.TorchEngine(
                self.weights_dir, self.cfg, self.tokenizer, device=device, dtype=dtype,
            )

        # Expose backend attributes for compatibility with existing callers/benchmarks.
        self.model = self._impl.model
        self.vocoder = self._impl.vocoder
        self.voices = self._impl.voices
        self.device = getattr(self._impl, "device", None)
        self.torch_dtype = getattr(self._impl, "torch_dtype", None)

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        return self._impl._get_schedule(n_steps, schedule)

    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str, schedule: str):
        return self._impl._patches(text, voice, seed, steps, style, schedule)

    def _patches_batch(self, text: str, voice: str, seed: int, steps: int, style: str,
                       schedule: str, batch_size: int) -> list:
        return self._impl._patches_batch(text, voice, seed, steps, style, schedule, batch_size)

    def stream(self, text: str, voice: str = VOICES[0]) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples as the model speaks, without writing a file."""
        state = {}
        pending = []
        for patch in self._impl._patches(text, voice, 697, 7, "normal", "cosine125_180"):
            pending.append(patch)
            if len(pending) == 2:  # 320 ms of audio
                yield self._impl.decode(self._impl.concat_patches(pending), state)
                pending.clear()
        if pending:
            yield self._impl.decode(pending[0], state)

    def generate(self, text: str, voice: str = "caramel-2-female", seed: int = 697,
                 steps: int = 16, style: str = "normal", schedule: str = "cosine125_180",
                 output: Optional[Path] = None, best_of: int = 4) -> Tuple[Path, float, float]:
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        t0 = time.perf_counter()
        raw_cands = self._impl._patches_batch(text, voice, seed, steps, style, schedule, best_of)
        decoded = []
        for patches, stopped in raw_cands:
            wav = self._impl.decode(patches)
            decoded.append((self._impl.to_numpy(patches), wav, stopped))
        best_idx = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = _master_audio(decoded[best_idx][1], SAMPLE_RATE)
        self._impl.clear_cache()

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if output is None:
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path, take = OUT_DIR / f"{name}.wav", 2
            while out_path.exists():
                out_path, take = OUT_DIR / f"{name}_{take}.wav", take + 1
        else:
            output = Path(output)
            if output.suffix.lower() != ".wav":
                output = output.with_name(output.name + ".wav")
            out_path = output if output.is_absolute() else OUT_DIR / output.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        import soundfile as sf

        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")

        elapsed = time.perf_counter() - t0
        duration = len(wav) / SAMPLE_RATE
        return out_path, duration, elapsed


def main():
    parser = argparse.ArgumentParser(
        description="Caramel-2 speech synthesis (MLX on Apple Silicon, PyTorch on Windows/Linux/CUDA)."
    )
    parser.add_argument("text", help="Text to speak (supports natural punctuation, um/uh, and <p:200>/<p:500>/<p:900>).")
    parser.add_argument("-v", "--voice", choices=VOICES, default="caramel-2-female", help="Voice (default: caramel-2-female).")
    parser.add_argument("--tone", choices=tuple(STYLES), default="normal", help="Delivery tone (default: normal).")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("-o", "--output", type=Path, help="Output file name, saved inside generations/ (or a full path).")
    parser.add_argument("--seed", type=int, default=697, help="Random seed (default: 697).")
    parser.add_argument("--steps", type=int, default=16, help="Flow steps (default: 16; 10 is faster).")
    parser.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4),
                        help="Parallel candidates to generate and auto-select from (default: 4).")
    parser.add_argument("--backend", choices=BACKENDS, default=None,
                        help="Inference backend (default: CARAMEL_BACKEND or auto: mlx if importable, else torch).")
    parser.add_argument("--device", choices=DEVICES, default="auto",
                        help="Device for the torch backend (default: auto; MLX ignores this option).")
    parser.add_argument("--dtype", choices=DTYPES, default=None,
                        help="Acoustic model dtype for the torch backend (default: fp32 on CPU, bf16 on supported CUDA).")
    args = parser.parse_args()

    if not args.text.strip():
        parser.error("there is no text to speak")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not (WEIGHTS / "model.safetensors").exists():
        parser.error(f"the model isn't in {WEIGHTS}. README.md has the download command.")

    try:
        engine = CaramelEngine(backend=args.backend, device=args.device, dtype=args.dtype)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    path, duration, elapsed = engine.generate(args.text, voice=args.voice, seed=args.seed, steps=args.steps,
                                              style=args.tone, schedule=args.schedule, output=args.output,
                                              best_of=args.best_of)
    print(f"Saved {path} ({duration:.2f}s audio in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
