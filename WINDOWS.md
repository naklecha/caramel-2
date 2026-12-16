# Caramel-2 on Windows and NVIDIA GPUs

The original `caramel.py` runs on MLX, which only works on Apple Silicon. `caramel_torch.py` is a
PyTorch port of the same model: same weights, same voices, same tones and the same command-line
options, running on an NVIDIA GPU with CUDA.

Tested on Windows 11 with an RTX 5070 Ti (16 GB). It should also work on Linux and on other NVIDIA
cards supported by the CUDA 12.8 build of PyTorch, but that hasn't been tested yet.

## set it up

You need an NVIDIA GPU with a recent driver, about 7 GB of free disk space (model plus PyTorch),
[uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/) on your PATH.

In PowerShell:

```powershell
git clone https://github.com/sdz-1997/caramel-2.git
cd caramel-2
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-cuda.txt

# download the model, about 2.4 GB
.venv\Scripts\hf.exe download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir weights
```

On Linux, use `.venv/bin/python` and `.venv/bin/hf` instead.

## make it talk

```powershell
.venv\Scripts\python.exe caramel_torch.py "Hey, um... I'm Caramel. This is actually my voice."
.venv\Scripts\python.exe caramel_torch.py --voice caramel-2-male --tone happy -o hello.wav "Wait, hold on... you actually got the apartment?"
```

Files are saved in `generations/`. Every option in the main README works the same way:
`--voice`, `--tone`, `--seed`, `--best-of`, `--steps`, `-o`, and the `<p:200>`, `<p:500>`, `<p:900>` pauses.

From Python, so the model loads only once:

```python
from pathlib import Path
from caramel_torch import CaramelEngine

engine = CaramelEngine()
path, seconds, took = engine.generate("Honestly, you can make me say anything.",
                                      voice="caramel-2-female", style="happy", output=Path("line.wav"))
```

## how it was checked

Five lines across both voices and four tones were transcribed with Whisper (large-v3-turbo) and
every word matched the input text. Output loudness lands on the same -16 LUFS target as the Mac version.
Sampling uses PyTorch's random generator, so a given `--seed` gives a different take than on a Mac.

## how fast it is

On an RTX 5070 Ti, after the first line (which takes about 40 s while CUDA warms up), the default
four takes make 3 to 4.5 seconds of audio in 9 to 17 seconds. That's roughly twice as slow as the
M3 Pro numbers in the main README. Nothing has been optimized yet: no CUDA graphs and no `torch.compile`.

## not ported yet

- `engine.stream()`, the live streaming mode
- `web.py`, the browser page

## license

Same as the original: Apache 2.0, with the [NOTICE](NOTICE) kept. Caramel-2 is made by
[Cloudy](https://cloudy.so). `caramel_torch.py` is a modified derivative of their `caramel.py`.
