# Caramel-2, a voice model that runs on your MacBook

> **Fork notice:** This repository is a performance-tuning fork of [naklecha/caramel-2](https://github.com/naklecha/caramel-2) maintained at [astitvagarhewal-star/caramel-2-recomped](https://github.com/astitvagarhewal-star/caramel-2-recomped), based on upstream commit `f44268ee688ffb1d857c65905e0e35a5e5dd30f8`. Original code and model are by Cloudy (https://cloudy.so); see [NOTICE](NOTICE) and [LICENSE](LICENSE). Modified source files contain modification notices as required by Apache License 2.0 §4(b). See [Performance fork](#performance-fork-benchmarks-and-changes-linux-x86_64) below for benchmarks and exact changes.

![Caramel-2](cover.png)

**Caramel-2 is a 1.1B parameter text-to-speech model that we believe is the current state-of-the-art at producing human-sounding audio.** It's free, open source and runs on consumer-grade hardware.

You type a sentence and it says it like a person would. It can laugh, hesitate and stutter the way humans do. There are two English voices, one female and one male, and everything runs offline on a Mac with Apple Silicon.

It was built entirely on [Cloudy](https://cloudy.so).

- [Listen to it](https://cloudy.so/caramel), the post has 16 clips
- [Download the model](https://huggingface.co/naklecha/caramel-2) from Hugging Face
- It's free to use, including commercially

## set it up

The easy way is to let your coding agent do it. Copy this prompt into Claude Code, Codex or Cursor. It asks what you want to make first, then sets everything up. If you don't have a Mac, it can try to get Caramel-2 running on what you do have, like an NVIDIA GPU. We've only tested it on Macs.

```text
Help me set up Caramel-2 and make something magical with it. Caramel-2 is a free, open source text-to-speech model that sounds like a real person talking. You handle the setup, I'll bring the ideas.

What it can do:
- Two English voices in one model, caramel-2-female and caramel-2-male, so two people can talk to each other.
- Six tones: normal, thinking, happy, excited, serious and shout.
- Pauses. Write <p:200>, <p:500> or <p:900> in the text for a short, medium or long one. They are hints, so the exact length varies.
- Hesitations and stutters. Type them the way people say them, like "um," or "I... I think so".
- Laughs and breaths. They come from the model when the line calls for them. There is no tag for them.
- A different take of the same line with another --seed. By default it makes four takes and keeps the cleanest. --best-of 1 makes one, about twice as fast.
- Streaming from Python, so audio starts playing while the rest is still being made. On an M3 Pro the first sound takes about 0.2 seconds.
- A local web page where I can type text, pick a voice and a tone, and hear it. Start it with .venv/bin/python web.py.
- It saves 48 kHz WAV files, and everything runs offline.

1. Look at my computer before you install anything. Caramel-2 is built for MacBooks and other Macs with Apple Silicon, and needs about 4 GB of free disk space.

2. Then talk to me, in one short message:
   - Tell me in a few friendly sentences what Caramel-2 can do, and that we can build something magical with it.
   - Give me three or four ideas. If you already know what I'm working on, fit them to that. Some starting points: a bedtime story with my kid's name in it, a phone call between two old friends, a tiny podcast about something I love, a voice for my app or game.
   - Ask me what topic I want to hear first, and whether I have something bigger in mind.
   - If this isn't a Mac with Apple Silicon, say so kindly. Explain that Caramel-2 is built for MacBooks and can be ported to other hardware, such as an NVIDIA GPU, and ask if I'd like you to do that.
   Wait for my answer. If I have no topic, pick a fun one yourself.

3. Set it up. On a Mac, check for git, uv and ffmpeg, and install any that are missing with Homebrew. Then run:
   git clone https://github.com/naklecha/caramel-2.git
   cd caramel-2
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   .venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
   The model is about 2.4 GB. Read README.md while it downloads.

   If I said yes to a port, get the code and the model the same way, but leave mlx out of the install. On Linux with an NVIDIA GPU, first try MLX's own CUDA build, mlx[cuda] at the version in requirements.txt. caramel.py may run on it with few changes. If that doesn't work, or on other hardware, rewrite the MLX parts in PyTorch. The whole model is in caramel.py and the weights are ordinary safetensors files. Nobody has tested Caramel-2 off a Mac yet, so tell me how it goes, and check that the speech is clear and says the right words before you call it done.

4. Make the first recording about my topic. Write a short script the way people really talk, with a hesitation, a pause or a change of tone where it fits, and use both voices if it suits the topic. Make each line its own file, one to three sentences long, since long text causes more mistakes. Write numbers out as words. For example:
   .venv/bin/python caramel.py --tone happy -o 01.wav "Wait, hold on... you actually got the apartment?"
   .venv/bin/python caramel.py --voice caramel-2-male -o 02.wav "I did. <p:500> I, um... I still can't believe it."
   Files are saved in generations/. Join the lines with ffmpeg and play the result for me, with afplay on a Mac. If a line sounds off, try another seed.

5. Ask me what I think and what we should make next, then help me build it. For anything with many lines, use CaramelEngine from Python so the model loads only once. Tell me where everything is installed and how to make it say anything I want.

If something fails, fix it and try again, or tell me exactly what is blocking you. Don't ask me to paste passwords, keys or tokens into this chat.
```

### or do it by hand

You need a Mac with Apple Silicon, about 4 GB of free disk space, and `uv` and `ffmpeg` (`brew install uv ffmpeg`).

```bash
git clone https://github.com/naklecha/caramel-2.git
cd caramel-2
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# download the model, about 2.4 GB
.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

## make it talk

```bash
.venv/bin/python caramel.py "Hey, um... I'm Caramel. This is actually my voice."
```

That saves a WAV file in `generations/`. Here's the male voice, and a tone:

```bash
.venv/bin/python caramel.py --voice caramel-2-male "Wait, hold on... you actually got the apartment?"
.venv/bin/python caramel.py --tone happy "I can't believe you remembered."
```

## what you can change

| | what to write |
| --- | --- |
| voice | `--voice caramel-2-female` (default) or `--voice caramel-2-male` |
| tone | `--tone normal`, `thinking`, `happy`, `excited`, `serious` or `shout` |
| hesitations | just type them, like `um,` or `I... I think so` |
| pauses | `<p:200>`, `<p:500>` or `<p:900>` in the text, for a short, medium or long pause |
| a different take | `--seed 42`, or any other number |
| speed | `--best-of 1` makes one take instead of four |
| file name | `-o hello.wav` |

The pauses are hints, not timers. We measured 145 takes and only 23 landed within 0.1 seconds of the number we asked for, so if the length matters, try a few seeds.

By default Caramel-2 makes four takes of every line and keeps the cleanest one.

## how fast it is

Measured on a MacBook Pro with an M3 Pro chip:

| text | audio | time to make it (default, four takes) | with `--best-of 1` |
| --- | ---: | ---: | ---: |
| 5 words | about 2 s | 4.5 s | 2.8 s |
| 14 words | about 3.5 s | 7.7 s | 3.5 s |
| 32 words | about 9 s | 17.7 s | 9.6 s |

So one take is ready in about the time it takes to play, and the default takes about twice as long.

If you stream it from Python, **you hear the first sound after about 0.2 seconds**, and it makes audio almost twice as fast as it plays. Streaming makes one quicker take, so it skips the "keep the cleanest one" step.

It used up to 5.3 GB of memory in these tests. Each time is the average of six runs, after the model has loaded.

## how good it is

We had each voice read 90 passages, almost 20,000 words in total. A speech recognizer wrote down what it heard, and we compared that with the original text. These are all first attempts, nothing was retried or picked by hand.

| | female | male | both |
| --- | ---: | ---: | ---: |
| words it got wrong | 3.06% | 4.13% | **3.60%** |
| naturalness (UTMOS, 1 to 5) | 3.70 | 3.78 | **3.74** |
| words per minute | 206 | 205 | 206 |

UTMOS is a model that predicts how natural a recording sounds to people. Higher is better.

Here's the same test split by what it was reading:

| | words tested | words it got wrong | naturalness |
| --- | ---: | ---: | ---: |
| scripted calls | 1,420 | 1.5% | 4.08 |
| essays | 5,756 | 1.6% | 3.32 |
| everyday calls | 2,552 | 1.6% | 3.80 |
| short exchanges | 990 | 2.1% | 3.81 |
| new conversations | 3,726 | 2.2% | 3.86 |
| long replies | 4,944 | 8.5% | 3.33 |
| numbers and letters | 304 | 10.2% | 3.89 |

### what it's bad at

- **Long replies.** They cause 59% of all the mistakes. Short exchanges do much better, so split long text into shorter pieces.
- **Numbers and letters.** It gets about 1 in 10 wrong, so listen back to phone numbers and codes.
- **Other languages.** It only speaks English.

We haven't compared it side by side with other voice models yet. "State-of-the-art" is what we believe after listening to it a lot, so [have a listen](https://cloudy.so/caramel) and decide for yourself.

## use it from python

```python
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate(
    "Honestly, you can make me say anything.",
    voice="caramel-2-female",
    style="happy",
)
```

To play audio while it's still being made, use `engine.stream(text, voice)`. It gives you chunks of 48 kHz mono audio.

## use it in your browser

```bash
.venv/bin/python web.py
```

Open http://127.0.0.1:7860, type some text, pick a voice and a tone, and press Generate. It works offline too.

### Windows / Linux / NVIDIA (PyTorch backend)

The fork adds a clean PyTorch implementation of the same model in `caramel_torch.py`; it reads the identical upstream `weights/*.safetensors` files. `caramel.py` shares the CLI, audio mastering, candidate scoring, output naming and `web.py` routes between backends. Backend selection is lazy: `--backend auto` (default, or `CARAMEL_BACKEND=auto`) uses MLX when `mlx.core` imports, otherwise PyTorch. `--backend mlx|torch` forces a backend, `--device auto|cpu|cuda` selects the Torch device, and `--dtype auto|fp32|bf16` selects the acoustic dtype (CPU defaults to FP32; CUDA defaults to BF16 when natively supported; the vocoder always runs in FP32).

PowerShell on Windows, from the repository root:

```powershell
# ffmpeg with libopus must be on PATH (or install: winget install Gyan.FFmpeg)
where.exe ffmpeg

py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
# CPU-only PyTorch (default):
.venv\Scripts\python.exe -m pip install -r requirements-windows.txt

# NVIDIA CUDA: install the wheel for your CUDA driver first, then the rest
# (check https://pytorch.org/get-started/locally/ for the current index tag):
# .venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu128
# .venv\Scripts\python.exe -m pip install -r requirements-windows.txt

# download the model, about 2.4 GB
.venv\Scripts\hf.exe download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights

# CPU (auto-selects torch because mlx is absent)
.venv\Scripts\python.exe caramel.py --backend torch --device cpu "Hey, um... I'm Caramel. This is actually my voice."
# NVIDIA GPU (auto dtype = BF16 when supported)
.venv\Scripts\python.exe caramel.py --backend torch --device cuda "Wait, hold on... you actually got the apartment?"
# Web UI with explicit backend/device
.venv\Scripts\python.exe web.py --backend torch --device cpu --port 7860
```

`requirements.txt` remains the untouched upstream Apple Silicon MLX requirements. `requirements-windows.txt` contains the Python 3.12 PyTorch/CUDA-or-CPU dependency set (no `mlx`). `vc_redist`/CUDA drivers are installed by the user as for any PyTorch setup.

#### Platform support status

Latest verification: **2026-12-17**.

| Platform / backend | Status |
| --- | --- |
| macOS Apple Silicon, MLX (`--backend mlx`) | Upstream-supported; MLX code and optimizations are preserved by this fork. Not re-benchmarked in this environment. |
| Linux x86_64 CPU, MLX (`--backend mlx`) | **Verified** on Python 3.12 with MLX 0.32.5: all 11 original optimization tests pass, shared suite 33/33 passes, and cold `import caramel` does not import `mlx` or `torch` (median `0.148 s` vs `0.170 s` on base). |
| Linux x86_64 CPU, PyTorch (`--backend torch --device cpu`) | **Verified** with torch 2.16.0+cpu: synthetic full pipeline and bounded real-weight parity checks pass (vocoder, `time_table` MLP, one acoustic transformer block); 33/33 tests pass. Not performance-tuned. |
| Linux x86_64, PyTorch CUDA (`--device cuda`, BF16) | Implemented but **not tested** here (no CUDA GPU in this environment). |
| Windows (`windows-latest` = Windows Server 2025), Python 3.12, PyTorch CPU | **Verified** by the `windows-smoke` GitHub Actions workflow (`.github/workflows/windows-smoke.yml`, run `50012492117` on `605c93c`): all steps succeeded and **17/17 tests passed in 4.2 s** with CPU torch 2.16.0. Covers lazy `--help`/imports, backend selection, synthetic Torch generation + vocoder, native ffmpeg Opus pipeline, `web.py` WAV listing/serving, `bench.py` fallbacks, scoring and duration cache. Synthetic tests only; no real weights were downloaded. |
| Windows 10/11 desktop, PyTorch CPU | Same supported code path as the verified Windows Server 2025 runner; **not manually tested on a desktop Windows 10/11 machine** (and real-weight end-to-end generation was not run in CI). |
| Windows, PyTorch CUDA | Implemented; **not tested** (no Windows NVIDIA GPU environment here). |

On CPU the PyTorch backend is a compatibility path, not a speed path: expect generation to be substantially slower than Apple Silicon MLX, especially FP32 on 2-core CPUs; use `--dtype bf16 --device cpu` only if your CPU supports it and measure, or use an NVIDIA GPU for BF16 acceleration. Full real-weight generation timing was not benchmarked on this low-memory Linux test machine; bounded component checks are used instead. Linux and Windows real-weight end-to-end generation with the PyTorch backend still need verification on a machine with the model weights downloaded.

#### PyTorch parity tolerances

Synthetic tiny-config tests (`tests/test_torch_parity.py`) compare every Torch building block and a deterministic end-to-end generation against MLX; random noise is injected identically because the two backends' RNG streams differ. Real-weight checks run each backend in a separate subprocess and exchange bounded `.npz` arrays. Measured worst-case differences on 2026-12-17 (Linux x86_64, MLX 0.32.5, torch 2.16.0+cpu):

| Check | Shape | Max abs diff | RMSE | Test tolerance (max abs / RMSE) |
| --- | --- | ---: | ---: | ---: |
| Real `FlowEstimator.time_table` | `(16,1,1,1024)` | `0.25` | `0.0170302` | `0.5 / 0.03` |
| Real vocoder full decode | `(7680,)` | `2.617e-07` | `2.687e-08` | `1e-4 / 1e-5` |
| Real vocoder streaming 2+2 vs full (MLX) | `(7680,)` | `2.747e-07` | `1.789e-08` | `1e-4 / 1e-5` |
| Real vocoder streaming 2+2 vs full (Torch) | `(7680,)` | `1.695e-07` | `1.709e-08` | `1e-4 / 1e-5` |
| Real acoustic transformer block output | `(1,3,2048)` | `0.0241451` | `0.00121969` | `0.05 / 0.005` |
| Real acoustic transformer block K cache | `(1,2,3,128)` | `0.0211775` | `0.00335735` | `0.05 / 0.01` |
| Real acoustic transformer block V cache | `(1,2,3,128)` | `0.000502914` | `4.55884e-05` | `0.005 / 0.001` |

Small differences on BF16 acoustic tensors come from operation/kernel ordering between MLX and PyTorch; the vocoder (always FP32) matches to ~`2.6e-7` max abs. `--help` and imports do not import `mlx` or `torch`; the existing MLX cold-import optimization is preserved (`import caramel` loads neither backend).

## Performance fork: benchmarks and changes (Linux x86_64)

This section documents changes made in this fork only. The original project description, credits and macOS timings above are unchanged. Caramel-2 was built by Cloudy (https://cloudy.so), and the model is distilled from VoxCPM2 by OpenBMB (Apache License 2.0); the unmodified [NOTICE](NOTICE) and [LICENSE](LICENSE) files are retained.

### Modified and added files

- `caramel.py` — modified: lazy imports of heavy optional dependencies; batched `FlowEstimator.time_table`; overlapped ffmpeg Opus encode/decode in `_master_audio`; minimal fast FFT length for `_score_candidates`; lazy `--backend auto|mlx|torch` selector (`CARAMEL_BACKEND`), shared CLI/output logic, Windows-aware ffmpeg discovery/error guidance and deadlock-safe threaded ffmpeg Opus round-trip. A modification notice is at the top of the file.
- `caramel_mlx.py` — added: the original MLX model/vocoder/engine implementation extracted from `caramel.py`, preserving all kept MLX optimizations and re-exported lazily by `caramel.py`.
- `caramel_torch.py` — added: clean PyTorch port of the acoustic model and vocoder loading the same upstream `weights/*.safetensors`; meta-device per-tensor loading, `--device/--dtype`, FP32 vocoder, and shared engine contract.
- `requirements-windows.txt` — added: Python 3.12 PyTorch/CUDA-or-CPU dependencies (no `mlx`); `requirements.txt` is untouched.
- `web.py` — modified: WAV duration caching by file stat in `_list_generations`; Windows-safe path/URL/file serving, explicit UTF-8 POST decoding, local bind/shutdown hardening, and `--backend/--device/--dtype` flags. A modification notice is at the top of the file.
- `bench.py` — added: deterministic, bounded benchmark and fidelity harness. `bench.py` and `benchmarks/baseline.json` were committed before any source optimization; later extended with cross-platform memory/CPU metadata fallbacks and explicit UTF-8 I/O.
- `tests/test_optimizations.py` — added: 11 lightweight unit/smoke checks for the changed code paths.
- `tests/test_torch_parity.py`, `tests/test_windows_compat.py` — added: synthetic and bounded real-weight Torch/MLX parity tests, and simulated-Windows compatibility/laziness tests.
- `.github/workflows/windows-smoke.yml` — added: `windows-latest` Python 3.12 CPU PyTorch smoke workflow using synthetic tests only (no weights download); passed 17/17 tests on 2026-12-17.
- `benchmarks/baseline.json`, `benchmarks/final.json`, `benchmarks/refs/`, `benchmarks/results/` — added: untouched baseline, clean final base-vs-HEAD results, reference outputs/digests, and one result JSON per kept experiment (plus the rejected experiment log).
- `LICENSE`, `NOTICE`, `cover.png`, `requirements.txt` — unmodified. (On Linux, `mlx-cpu==0.32.5` was installed alongside `mlx==0.32.5` in the local `.venv` for measurement; `requirements.txt` was deliberately left untouched.)

### Kept optimizations (one isolated commit each)

All source changes are Apache-2.0 and preserve numerical outputs within the tolerances recorded in `bench.py` (21/21 fidelity checks passed on the final run, including exact digests for tokenizer ids, guidance schedule, candidate selection and web responses).

1. **Lazy imports** (`ed8d124`): moved `scipy`, `pyloudnorm`, `soundfile` and `tokenizers` imports inside the functions that use them. Cuts cold `import caramel` / CLI startup by ~78–79% and reduces worker RSS.
2. **Batched `FlowEstimator.time_table`** (`2da7acf`): computes sinusoidal time embeddings and the time MLP over the whole schedule in one call instead of one call per step; bit-exact output and ~52% lower latency.
3. **Overlapped ffmpeg Opus round-trip** (`643ab57`): `_master_audio` now runs the encoder and decoder ffmpeg processes concurrently as a pipeline instead of waiting for encode to finish before starting decode; byte-identical PCM output and ~36% lower latency.
4. **Minimal fast FFT length for scoring** (`895a941`): `_score_candidates` autocorrelation now uses the smallest 2/3/5-smooth FFT size that avoids circular wrap-around (`>= win + lag_hi`, 2187 instead of 4096). Selected candidate indices are unchanged on all tested cases; ~29% lower latency.
5. **Web duration cache** (`501336a`): `_list_generations` caches each WAV's duration keyed by `(mtime_ns, size)` and invalidates removed/changed files, avoiding reopening 150 WAVs per request; response bytes identical and cache invalidation is tested; ~85% lower `/api/list` latency.

The test suite was added in `32de521`.

### Hardware and environment

Measured on this machine, not on an Apple Silicon Mac:

- CPU: Intel Core i3-7020U @ 2.30 GHz (2 physical cores / 4 logical threads, AVX2/FMA)
- RAM: 3.68 GiB total (about 2.3 GiB available during the final run) plus 5.5 GiB zram swap; memory pressure/swap strongly affects full-engine load times
- GPU: none usable (Intel HD 620 / AMD Radeon R5 M230); CPU-only MLX (`mlx-cpu==0.32.5`)
- OS: Linux 7.3.7-zen1-1-zen x86_64 (glibc 2.44)
- Python: 3.12.16; numpy 2.2.6, scipy 1.15.3, soundfile 0.13.1, pyloudnorm 0.2.0, tokenizers 0.22.2, huggingface-hub 0.36.2
- ffmpeg: n9.1 at `/usr/bin/ffmpeg` with libopus

### What the benchmark measures (and what it does not)

Full end-to-end speech generation is infeasible to benchmark repeatedly on this 2-core, 3.7 GiB machine: a single load plus inference pass is dominated by swapping and would take tens of minutes, so `bench.py` uses bounded, deterministic real-workload component suites with fixed seeds, run in isolated subprocesses so peak RSS is meaningful:

- `startup`: cold subprocess `import caramel`, `import web`, and `caramel.py --help`
- `tokenizer`: real `tokenizer.json` encoding (1000-encode batches)
- `schedule`: all four `_guidance_schedule` builders and `FlowEstimator.time_table` using the real `time_mlp` / `delta_time_mlp` weights from `model.safetensors`
- `master_audio`: real `_master_audio` on a deterministic 2.5 s 48 kHz signal, including the ffmpeg Opus round-trip
- `score_candidates`: real `_score_candidates` on 4 × 3 s deterministic candidates, checking selected indices
- `vocoder`: real `CaramelVocoder` load + seed-42 4-frame decode, plus streaming 2+2 frames vs full decode equivalence
- `engine_load`: one cold `CaramelEngine()` initialization in a fresh process
- `web`: real `ThreadingHTTPServer` + `Handler` with 150 deterministic WAV files; GET `/`, `/api/list`, `/generations/take_000.wav`, POST `/api/generate` (stub engine); checks cache invalidation and local-Host rejection

Fidelity is checked against committed reference outputs in `benchmarks/refs/` with tolerances in `bench.py` (exact for integer/binary outputs). **Limitation:** this does not measure full-generation wall time or perceptual audio quality; quality is checked numerically via reference arrays/digests and the unit tests, not by listening.

### Results: clean base vs HEAD

Baseline is a fresh clean worktree of upstream base commit `f44268ee688ffb1d857c65905e0e35a5e5dd30f8`; HEAD results are from `32de521` (the optimized source/test commit immediately before this README update), measured in the same session with the same `bench.py`, weights, environment and isolated workers. Base and HEAD both passed all fidelity checks. Full data is in `benchmarks/final.json` (with the embedded baseline under `baseline_full`); the original pre-optimization run is `benchmarks/baseline.json`.

Medians below (latency lower is better; throughput higher is better):

| Metric | Base | HEAD | Change | Notes |
| --- | ---: | ---: | ---: | --- |
| Startup: `import caramel` | 1016.65 ms | 214.71 ms | −78.9% | kept: lazy imports |
| Startup: `import web` | 1035.14 ms | 265.39 ms | −74.4% | kept: lazy imports |
| Startup: `caramel.py --help` | 1057.78 ms | 235.53 ms | −77.7% | kept: lazy imports |
| `FlowEstimator.time_table` | 76.78 ms | 36.45 ms | −52.5% | kept: batching; throughput 13.02 → 27.43 calls/s (+110.6%) |
| `_master_audio` (2.5 s input) | 280.09 ms | 179.41 ms | −35.9% | kept: ffmpeg pipeline; throughput 8.93 → 13.93 audio_s/s (+56.1%) |
| `_score_candidates` (4 candidates) | 167.56 ms | 119.73 ms | −28.5% | kept: FFT length; throughput 5.97 → 8.35 calls/s (+39.9%) |
| Web `GET /api/list` (150 WAVs) | 16.93 ms | 2.55 ms | −85.0% | kept: duration cache; throughput 59.06 → 392.74 req/s (+565.0%) |
| `_guidance_schedule` | 0.0263 ms | 0.0269 ms | +2.4% | untouched path; within run-to-run noise |
| Tokenizer encode | 0.0377 ms | 0.0377 ms | +0.1% | unchanged |
| `CaramelVocoder.decode` (4 frames) | 4977.41 ms | 4977.08 ms | −0.0% | unchanged; vocoder micro-optimizations rejected (see below) |
| `CaramelVocoder` load | 442.16 ms | 386.51 ms | −12.6% | single warm load; noisy, not claimed as an optimization |
| `CaramelEngine()` cold init | 46258.84 ms | 52817.20 ms | +14.2% | single run; swap/page-cache dominated, not a real regression or win (see note) |
| Web `GET /` | 0.9115 ms | 0.8651 ms | −5.1% | untouched path; within noise |
| Web `GET /generations/take_000.wav` | 1.0094 ms | 1.0056 ms | −0.4% | untouched path |
| Web `POST /api/generate` (stub) | 1.0681 ms | 1.1381 ms | +6.6% | untouched path; within noise |

Note on `CaramelEngine()` init: it is a single cold worker run and varies heavily with swap/page cache. Across full passes in this session, base/untouched runs measured 53.6 s (`baseline.json`) and 46.3 s (fresh base worktree), while optimized-source runs measured 45.0–52.8 s. The final +14.2% difference is therefore measurement noise, not an effect of the patches.

Peak RSS in isolated workers also fell for workers that no longer eagerly import unused heavy modules: tokenizer 145.8 → 83.2 MiB, schedule 120.8 → 54.0 MiB, web 109.8 → 45.2 MiB, score 160.3 → 135.5 MiB, master 117.9 → 113.6 MiB. Engine-load RSS (1977 → 1864 MiB) is single-run and noisy, so no memory improvement is claimed for the model itself.

### Reverted / rejected experiments

- **Lazy `soundfile` import in `web.py`**: measured 264.4 → 258.1 ms (−2.4%) in a full pass, but a tighter alternating 12-run A/B gave 266.7 → 263.1 ms (−3.6 ms, ~1.4%), within noise because numpy is already loaded. Reverted `web.py` to only the duration cache; result saved as `benchmarks/results/rejected_web_lazy_soundfile.json`.
- **Vocoder micro-optimizations**: removed inner per-block `mx.eval`, precomputed Snake reciprocals, and used `mx.compile` for residual and up blocks. Outputs were bit-identical (`max_diff 0.0`), but timings were unchanged (`decode` ~4.96–4.98 s vs ~4.98 s; compiled residual 0.124 s vs 0.129 s; compiled up 1.143 s vs 1.146 s). Profiling showed conv/conv-transpose kernels dominate (block 2 alone: 1.142 s conv_transpose1d and 0.105 s conv1d vs ~0.007 s Snake). Rejected; no source change.
- **Caching filter coefficients and `pyloudnorm.Meter` in `_master_audio`**: would save under 1 ms of the ~179 ms total (ffmpeg dominates); not pursued.

### Remaining bottlenecks

- **Vocoder decode** (~4.98 s for 4 frames = 0.16 s of audio on this CPU) is dominated by MLX CPU `conv1d` / `conv_transpose1d` kernels and is the main inference-time cost; Python-level and compile experiments did not move it.
- **Full inference** (prefix building, flow/AR steps, streaming) was not benchmarked end-to-end on this machine due to RAM/CPU limits; no full-generation speedup is claimed.
- **`_master_audio`** (~179 ms) is still dominated by the two ffmpeg Opus subprocesses; they are now overlapped, but avoiding the Opus round-trip would change the audio output.
- **`_score_candidates`** (~120 ms) remains FFT-dominated even with the smaller FFT length.
- **`CaramelEngine()` cold load** (~46–53 s) is swap/page-cache bound on this machine and untouched.
- **Web server** `GET /generations/*` still reads whole WAV files into memory, and generation still runs on a single-worker executor; both were left unchanged.

### Reproduce

Prerequisites are the same as above, with model weights in `weights/` (see the upstream setup instructions; `weights/` is git-ignored). On Linux, `import mlx` requires `mlx-cpu` installed at the matching version (this local environment used `mlx-cpu==0.32.5` with `mlx==0.32.5`; `requirements.txt` was not changed).

```bash
# from the repository root, with .venv set up and weights/ present
.venv/bin/python bench.py --out benchmarks/final.json --compare benchmarks/baseline.json
.venv/bin/python -m unittest discover -s tests -v
```

To recreate the exact clean base-vs-HEAD comparison in `benchmarks/final.json`:

```bash
git worktree add --detach /tmp/caramel-base f44268ee688ffb1d857c65905e0e35a5e5dd30f8
ln -s "$PWD/weights" /tmp/caramel-base/weights
cp bench.py /tmp/caramel-base/bench.py
mkdir -p /tmp/caramel-base/benchmarks
cp -r benchmarks/refs /tmp/caramel-base/benchmarks/refs
.venv/bin/python /tmp/caramel-base/bench.py --out /tmp/final_base.json --refs /tmp/caramel-base/benchmarks/refs
.venv/bin/python bench.py --out benchmarks/final.json --compare /tmp/final_base.json --embed-baseline
```

Timings vary between runs on this low-memory CPU-only machine (especially single-run `engine_load` and cold process timings); compare medians and repeat passes when evaluating future changes.

## license

Apache 2.0. You can use it, change it, fine-tune it and sell things made with it. If you share the model or something built from it, keep the [LICENSE](LICENSE) and [NOTICE](NOTICE) files and credit [Cloudy](https://cloudy.so).
