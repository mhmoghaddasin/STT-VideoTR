# AV Understand

Local, GPU-based pipeline that turns an audio file, a video-with-sound file, or a
silent video file into either a transcript or a natural-language description,
depending on what the caller asks for.

```
Sound file            -> transcript
Video (with sound)     -> transcript   OR   description (dialogue + visuals)
Video (without sound)  -> description (visuals only)
```

Speech-to-text runs locally. The default description route now uses the
OpenAI-compatible remote vision/text model configured in `config/models.yaml`.

## Models used (tuned for 6 GB VRAM)

| Task | Model | Approx. VRAM | Why |
|---|---|---|---|
| Persian speech-to-text | `Neurai/Qwen3-ASR-1.7B-Persian` | ~3.4-4 GB | Persian Qwen3-ASR checkpoint; default for Persian description/transcription text |
| Persian Whisper fallback | `vhdm/whisper-large-fa-v1` | ~2-4 GB | Still available with `engine=persian-whisper` |
| Multilingual speech-to-text | `Qwen/Qwen3-ASR-1.7B` | ~3.4-4 GB | Used for `language=auto` or future non-Persian language support |
| Timestamping / fallback STT | `faster-whisper` (`medium`, int8) | CPU in laptop config | Provides reliable caption segment timing and fallback transcription |
| Video / image understanding + context summary | `/home/Qwen3.5-35B-A3B-AWQ` via OpenAI-compatible server | Remote | Stronger remote model for visual notes and QA-ready descriptions |
| Local VLM fallback | `Qwen/Qwen3-VL-2B-Instruct` (4-bit quantized) | ~2 GB | Available by setting `vision.provider: local-qwen3-vl` |

The service defaults to Persian (`language.default: fa`) but accepts
`language=auto` / `language=detect` to let the multilingual STT engines detect
the spoken language. **Only one major GPU model should be resident at a time** -
the router unloads STT before loading the VLM in fused description paths.

### About your specific GPU

An RTX 4050 Laptop GPU has 6 GB total, but your snapshot showed ~5.3 GB
already claimed by other processes (Windows compositor, browser GPU
acceleration, etc.) - leaving well under half the card actually free. Before
running anything:

- Close browser tabs / apps that use GPU acceleration (check Task Manager's
  GPU column, or `nvidia-smi` if available on Windows).
- Consider disabling hardware acceleration in your browser while you're
  actively using this pipeline.
- If you still hit `CUDA out of memory`, drop `vision.quantization` to
  `"4bit"` is already the smallest safe option here - the next lever is
  reducing `max_frames` further (e.g. to 8) in `config/models.yaml`, which
  trades some temporal detail in video descriptions for a smaller activation
  footprint.
- Set this environment variable before running - it reduces memory
  fragmentation, which matters more on small GPUs:
  ```bash
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # Linux/WSL
  set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # Windows cmd
  ```

### Accuracy trade-off, honestly

Going from 1.7B/8B models down to 0.6B/2B does cost some accuracy - smaller
ASR models make more mistakes on accented or noisy speech, and the 2B VLM's
descriptions will be less detailed and occasionally miss smaller objects or
subtler actions than the 8B model would catch. This is the real trade-off of
a 6 GB card rather than something the code can fully hide. If accuracy on a
specific batch of files matters more than local/offline processing, consider
temporarily renting a cloud GPU (e.g. a single L4 or A10, a few dollars/hour)
to run the 16 GB config from the original build for that batch.

## Deployment roadmap

### Phase 1: your laptop (now)

Before treating this as "done" on the laptop, run through this checklist -
some of it hasn't been exercised yet even though the core paths work well:

- [x] Audio transcription (English, Persian)
- [x] Video with sound -> transcript
- [x] Video with sound -> fused description
- [ ] **Video without sound -> description** - test this with a real silent
      clip, or synthesize one from a file you already have:
      `ffmpeg -i your_video.mp4 -c copy -an silent_test.mp4`
- [x] FastAPI endpoints for `/description` and streaming `/captioning`
- [ ] A corrupted or unsupported file, to confirm it fails with a clear error
      rather than a confusing traceback
- [ ] Confirm `stt.fallback.device` in `config/models.yaml` matches what you
      actually want (`cuda` if you installed the cuBLAS/cuDNN pip packages,
      `cpu` otherwise)

### Phase 2: a remote server with more VRAM (later)

A second config profile, `config/models.server.yaml`, is included for when
you move to bigger hardware - larger unquantized VLM, more sampled frames,
Whisper large-v3 instead of medium. Switch to it without touching code:

```bash
export AV_CONFIG_PATH=config/models.server.yaml   # Linux/macOS on the server
```

Beyond just swapping the config, moving to a server changes a few things
that don't matter on a single-user laptop but do matter once this might
serve more than one request at a time:

- **GPU serialization is now handled** - `Router` holds a lock so concurrent
  requests don't collide on the GPU. This was added specifically with the
  server phase in mind; it's a no-op overhead-wise for single-user CLI use.
- **Not yet handled, worth adding before real multi-user use:**
  - Auth/access control on the API (currently wide open on whatever port you
    bind it to)
  - Request queuing/timeouts if you expect bursts of concurrent requests -
    the lock prevents corruption but callers will simply block waiting their
    turn, with no queue depth limit or timeout right now
  - Structured logging/metrics instead of the current print-to-console output
  - Most likely a Linux server, which sidesteps the Windows-specific ffmpeg
    PATH and CTranslate2 DLL issues you hit here entirely - `apt install
    ffmpeg` and standard CUDA/cuDNN install typically "just work" on Linux

## Docker

For running as a service (Phase 2, server deployment):

```bash
docker compose up --build
```

This builds the image, starts the API on port 8000, and persists downloaded
model weights in a named volume (`hf_cache`) so they survive container
restarts and rebuilds - you won't re-download multi-GB checkpoints every time
you rebuild the image.

Requires the **NVIDIA Container Toolkit** on the host so `--gpus all` /
Compose's GPU device reservation can actually reach the GPU from inside the
container - see https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html.
This is a standard install on a Linux GPU server; it's the kind of thing
worth confirming is already set up before your first deploy there.

To switch to the bigger-VRAM server config profile, edit the `AV_CONFIG_PATH`
line in `docker-compose.yml` (or override at the command line):
```bash
docker run --gpus all -e AV_CONFIG_PATH=config/models.server.yaml ...
```

Without Compose:
```bash
docker build -t av-understand .
docker run --gpus all -p 8000:8000 -v hf_cache:/root/.cache/huggingface av-understand
```

The CLI (`caption`, `transcribe`, `describe`) isn't exposed through Docker
yet - the image runs the API service by default. If you want to run CLI
commands inside the container too (e.g. for batch processing on the server
without going through HTTP), that's a small addition - ask when you get there
and know how you'll actually be using it.

## Requirements

- Linux (or WSL2), Python 3.10+
- NVIDIA GPU, 6 GB+ VRAM, recent driver + CUDA 12.x
- `ffmpeg` installed system-wide (`apt install ffmpeg` / `brew install ffmpeg`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Build transformers from source if pip hasn't caught up to Qwen3-VL yet:
# pip install git+https://github.com/huggingface/transformers accelerate
```

Model weights download automatically from Hugging Face on first use and are
cached under `~/.cache/huggingface`. To pre-download:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('vhdm/whisper-large-fa-v1'); d('Qwen/Qwen3-ASR-1.7B'); d('Qwen/Qwen3-VL-2B-Instruct')"
```

If your network requires it, `huggingface-cli login` first for gated models
(none of the ones above are gated as of writing, but check the model cards).

## Usage

### CLI

```bash
# Transcribe an audio file
python -m src.cli transcribe path/to/audio.mp3

# Transcribe a video that has speech
python -m src.cli transcribe path/to/talk.mp4

# Describe a silent video
python -m src.cli describe path/to/silent_clip.mp4

# Describe a video with sound (combines dialogue + visuals)
python -m src.cli describe path/to/talk.mp4 --include-audio

# Force output language / force input language for STT
python -m src.cli transcribe audio.wav --language fa

# Let the multilingual engine detect the spoken language
python -m src.cli transcribe audio.wav --language auto
```

Add `--json` to any command for machine-readable output.

### Captions (burned-in subtitles, like YouTube)

```bash
python -m src.cli caption path/to/video.mp4
```

This gets timestamps via faster-whisper and, by default for Persian, re-runs
each timed segment through `vhdm/whisper-large-fa-v1` for stronger caption text.
It writes an `.srt` subtitle file next to the source video, burns captions into
a new video file (`<name>_captioned.mp4`), and opens it in your default player.

Options:
```bash
python -m src.cli caption video.mp4 --language fa      # force input language
python -m src.cli caption video.mp4 --language auto    # multilingual detection path
python -m src.cli caption video.mp4 --engine whisper   # faster, no Persian refinement
python -m src.cli caption video.mp4 --no-open           # skip auto-opening
python -m src.cli caption video.mp4 --output out.mp4    # custom output path
```

Note: burning captions re-encodes the video's picture stream (captions are
pixels, not a toggleable overlay), so this takes noticeably longer than plain
`transcribe` or `describe` on longer files - audio is copied unchanged to
keep this as fast as possible.

### API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

The service exposes two task-focused upload endpoints:

```bash
# Description: accepts audio or video. Defaults to Persian input/output.
curl -X POST http://localhost:8000/description \
  -F "file=@talk.mp4" \
  -F "language=fa" \
  -F "output_language=fa"
```

Use `language=auto` when you want language detection instead of the default
Persian path:

```bash
curl -X POST http://localhost:8000/description \
  -F "file=@talk.mp4" \
  -F "language=auto" \
  -F "output_language=fa"
```

For audio files, `/description` transcribes the speech and returns a concise,
QA-ready context description. For video files, it also samples/describes video
frames and generates one combined context summary. The raw transcript and raw
visual notes remain available in `raw_transcript` and `raw_visual_description`
for debugging or downstream use.

```bash
# Captioning/transcription: accepts audio or video and streams timestamped
# Server-Sent Events as segments are decoded. -N disables curl buffering.
curl -N -X POST http://localhost:8000/captioning \
  -F "file=@talk.mp4" \
  -F "language=fa"
```

`/captioning` does not create a background job and does not return a finished
video later. After the multipart upload is received, it streams events like:

```text
event: segment
data: {"event":"segment","segment":{"index":1,"start":0.0,"end":2.4,"text":"..."}}
```

A video player UI can use each segment's `start` and `end` values to render the
Persian caption under the matching frame while playback continues.

The legacy generic endpoint still exists:

```bash
curl -X POST http://localhost:8000/process \
  -F "file=@talk.mp4" \
  -F "mode=auto"          # auto | transcribe | describe
```

`mode=auto` picks transcript for anything with speech and description for
silent video, matching the default behavior your manager described. Force
`transcribe` or `describe` explicitly to override.

## How routing works

1. `src/media/probe.py` inspects the file with `ffprobe`: does it have a video
   stream? Does it have an audio stream? Is the audio stream silent/empty?
2. `src/pipeline/router.py` picks a path:
   - audio only, transcribe/auto -> STT
   - audio only, describe -> STT + transcript summary
   - video, has real audio, mode=transcribe (or auto) -> STT on extracted audio
   - video, has real audio, mode=describe -> STT + VLM, fused into one description
   - video, no audio (or mode=describe forced on silent video) -> VLM only
   - captioning endpoint -> faster-whisper timestamped segment stream;
     Persian default re-transcribes each timed segment with `whisper-large-fa-v1`
3. Engines lazy-load on first use and are cached per-process; call
   `engine.unload()` (exposed via CLI `--low-memory`) to free VRAM between
   very different tasks if you're memory constrained.

## Notes on Persian + Language Detection

- The service default is Persian because the first production target is Persian
  audio/video. This routes Persian STT through
  `Neurai/Qwen3-ASR-1.7B-Persian` by default. Long description/captioning paths
  may still use faster-whisper for VAD/timing, but the Persian text refinement
  uses the configured Persian text engine.
- Pass `language=auto` or `--language auto` when you want language detection.
  That path uses multilingual STT instead of the Persian-only refinement.
- `vhdm/whisper-large-fa-v1` is a Transformers model, not a CTranslate2 model,
  so it is loaded with the Hugging Face Transformers pipeline. faster-whisper
  remains in the pipeline for timestamp generation.
- Force the old Persian Whisper route with `engine=persian-whisper`, or force
  the generic Qwen route with `engine=qwen3-asr`.

## Extending

- The default vision/text description route uses the OpenAI-compatible remote
  server configured in `config/models.yaml`. Switch `vision.provider` back to
  `local-qwen3-vl` to use the local Qwen3-VL wrapper instead.
- `src/vision/qwen3_vl.py`, `src/vision/openai_compatible.py`, and
  `src/stt/qwen3_asr.py` are thin wrappers; model/provider changes should stay
  isolated in those wrappers plus `config/models.yaml`.
- For diarization ("who said what"), add `pyannote.audio` as a separate stage
  between audio extraction and STT - not included here since it wasn't part
  of the spec, but the router is structured to make it easy to insert.
