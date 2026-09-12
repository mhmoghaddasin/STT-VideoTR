# AV Understand

AV Understand is a FastAPI service and CLI for processing uploaded audio and
video files. The API has two main endpoints:

- `POST /description` accepts an audio or video file and returns a
  natural-language description of its content.
- `POST /captioning` accepts an audio or video file with speech and returns a
  ZIP containing captioned media, segment JSON, and SRT subtitles.

The service is configured for Persian by default, but callers can pass
`language=auto` for language detection or provide another supported language
code where the selected speech model supports it.

## What It Does

| Input file | `/description` | `/captioning` |
| --- | --- | --- |
| Audio with speech | Transcribes the speech and summarizes what the audio is about. | Creates a captioned MP4 from the audio plus JSON and SRT files. |
| Video with speech | Combines speech transcription with visual frame understanding into one description. | Creates a captioned MP4 video plus JSON and SRT files. |
| Silent video | Describes the visible content only. | Not supported because captions require usable audio. |

There is also a legacy `POST /process` endpoint that accepts a `mode` field
(`auto`, `transcribe`, or `describe`). New integrations should use
`/description` or `/captioning` directly.

## API

Start the API:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Browser UI:

```text
http://localhost:8000/
```

The UI accepts an audio or video upload, lets the user choose
`qwen3-asr-persian` or `persian-whisper` for caption text, and downloads the
captioning ZIP when processing completes. The default UI model is
`qwen3-asr-persian`.

### Description Endpoint

`/description` receives a multipart upload and returns a JSON `ProcessResult`.

```bash
curl -X POST http://localhost:8000/description \
  -F "file=@sample.mp4" \
  -F "language=fa" \
  -F "output_language=fa"
```

Use language detection instead of forcing Persian:

```bash
curl -X POST http://localhost:8000/description \
  -F "file=@sample.mp4" \
  -F "language=auto" \
  -F "output_language=en"
```

Response fields:

| Field | Meaning |
| --- | --- |
| `kind` | Always `description` for this endpoint. |
| `text` | Final description returned to the caller. |
| `detected_language` | Detected or selected speech language, when available. |
| `engine` | Model route used for the result. |
| `had_video` / `had_audio` | Whether the uploaded media contained video or audio streams. |
| `raw_transcript` | Raw speech transcription when the input had usable audio. |
| `raw_visual_description` | Raw visual notes when the input had video. |

For audio-only input, the endpoint transcribes the speech and asks the
configured text/vision model to create a concise content description. For video
with speech, it combines the transcript and sampled visual frames. For silent
video, it only describes the visible frames.

### Captioning Endpoint

`/captioning` receives a multipart upload and returns a ZIP by default.

```bash
curl -X POST http://localhost:8000/captioning \
  -F "file=@sample.mp4" \
  -F "language=fa" \
  -F "model=qwen3-asr-persian" \
  -o captioning_result.zip
```

Supported `model` values:

| Model value | Caption text model |
| --- | --- |
| `qwen3-asr-persian` | `Neurai/Qwen3-ASR-1.7B-Persian` |
| `persian-whisper` | `vhdm/whisper-large-fa-v1` |

The ZIP contains:

```text
captioned_media.mp4
segments.json
captions.srt
```

For video uploads, `captioned_media.mp4` is the uploaded video with burned-in
subtitles. For audio uploads, the service creates an MP4 with the original
audio and a static background so the captions can be viewed visually.

`segments.json` contains metadata and one object per caption segment:

```json
{
  "source_filename": "sample.mp4",
  "input_type": "video",
  "language": "fa",
  "model": "qwen3-asr-persian",
  "segment_count": 1,
  "segments": [
    {
      "index": 1,
      "start": 0.0,
      "end": 2.4,
      "text": "...",
      "detected_language": "fa",
      "engine": "qwen3-asr:Neurai/Qwen3-ASR-1.7B-Persian"
    }
  ]
}
```

The old streaming response is still available with `output=stream`:

```bash
curl -N -X POST "http://localhost:8000/captioning?output=stream" \
  -F "file=@sample.mp4" \
  -F "language=fa" \
  -F "model=persian-whisper"
```

Stream event sequence:

```text
event: started
data: {"event":"started","file_path":"...","had_video":true,"had_audio":true,"duration_seconds":12.3,"message":"captioning started"}

event: segment
data: {"event":"segment","file_path":"...","had_video":true,"had_audio":true,"duration_seconds":12.3,"segment":{"index":1,"start":0.0,"end":2.4,"text":"...","detected_language":"fa","engine":"whisper-large-fa-v1"}}

event: completed
data: {"event":"completed","file_path":"...","had_video":true,"had_audio":true,"duration_seconds":12.3,"segment_count":1,"message":"captioning completed"}
```

A client video player can render each `segment.text` during the matching
`start` to `end` interval when using stream mode. If the uploaded file has no
usable audio track, the endpoint returns HTTP 400.

## Routing Behavior

The media probe uses `ffprobe` to inspect uploaded files and detect:

- whether the file has a video stream,
- whether the file has an audio stream,
- whether the audio track is effectively silent.

Routing is then handled by `src/pipeline/router.py`:

| Request | Route |
| --- | --- |
| Audio + `describe` | Speech-to-text, then spoken-content description. |
| Video with audio + `describe` | Speech-to-text, visual description, then fused description. |
| Video without usable audio + `describe` | Visual description only. |
| Audio/video with audio + `captioning` | Timestamped speech segments, JSON/SRT files, and captioned MP4 output. |
| `process` with `mode=auto` | Transcribes files with real audio; describes silent video. |

GPU access is serialized inside the router so concurrent API requests do not
try to load or run multiple large models at the same time.

## Models And Configuration

Model choices live in `config/models.yaml`. The current laptop-oriented config
uses:

- Persian STT: `Neurai/Qwen3-ASR-1.7B-Persian`
- Persian Whisper refinement: `vhdm/whisper-large-fa-v1`
- Timestamping and fallback STT: `faster-whisper`
- Description and visual understanding: an OpenAI-compatible remote model
  configured under `vision`
- Optional local VLM fallback: `Qwen/Qwen3-VL-2B-Instruct`

Use `AV_CONFIG_PATH` to switch config profiles without changing code:

```bash
export AV_CONFIG_PATH=config/models.server.yaml
```

On Windows PowerShell:

```powershell
$env:AV_CONFIG_PATH = "config/models.server.yaml"
```

Runtime cache and temporary paths are configured under `runtime` in
`config/models.yaml`. Local model caches, temporary files, logs, generated
captions, and local test media are intentionally ignored by Git.

## Requirements

- Python 3.10+
- `ffmpeg` and `ffprobe` available on `PATH`
- NVIDIA GPU for the configured CUDA models
- CUDA-compatible PyTorch installation
- Python dependencies from `requirements.txt`

For low-VRAM machines, close other GPU-heavy applications before running the
service. If you hit CUDA memory fragmentation, set:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

On Windows PowerShell:

```powershell
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Model weights are downloaded automatically on first use and cached locally.

## CLI Usage

Transcribe an audio file or a video with speech:

```bash
python -m src.cli transcribe path/to/file.mp3 --language fa
python -m src.cli transcribe path/to/video.mp4 --language auto
```

Describe audio or video:

```bash
python -m src.cli describe path/to/audio.wav --language fa --output-language fa
python -m src.cli describe path/to/video.mp4 --language fa --output-language fa
```

Generate a captioned video file with burned-in subtitles:

```bash
python -m src.cli caption path/to/video.mp4 --language fa
```

The CLI caption command writes an `.srt` file and a new
`*_captioned.mp4` video next to the source file unless an explicit output path
is provided. The API packages the rendered media, `segments.json`, and
`captions.srt` into one ZIP response.

Add `--json` to `transcribe` or `describe` for machine-readable output.

## Docker

Run the API with Docker Compose:

```bash
docker compose up --build
```

The service listens on port `8000`. The Compose file mounts a named Hugging Face
cache volume so downloaded model weights survive container rebuilds.

Running without Compose:

```bash
docker build -t av-understand .
docker run --gpus all -p 8000:8000 -v hf_cache:/root/.cache/huggingface av-understand
```

Docker GPU access requires the NVIDIA Container Toolkit on the host.

## Project Structure

```text
config/                 Model and runtime configuration
src/api/                FastAPI application and upload endpoints
src/media/              ffmpeg/ffprobe media inspection and extraction helpers
src/pipeline/           Routing, caption streaming, schemas, language helpers
src/stt/                Speech-to-text engine wrappers
src/subtitles/          SRT writing helpers
src/vision/             Remote and local vision/text model wrappers
tests/                  Unit tests for routing and OpenAI-compatible vision calls
Dockerfile              GPU-enabled API container
docker-compose.yml      Local/server Compose service
requirements.txt        Python dependencies
```

The old top-level `project/` folder is not part of the current tracked
repository structure.

## Tests

Run the unit tests:

```bash
pytest
```

The tests monkeypatch model calls, so they validate routing behavior without
loading the real GPU models.
