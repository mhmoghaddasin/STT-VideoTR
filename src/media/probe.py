"""Inspect a media file: does it have video? Audio? Is the audio meaningful?"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.media.binaries import ffmpeg_binary, ffprobe_binary


@dataclass
class MediaInfo:
    path: Path
    has_video: bool
    has_audio: bool
    duration_seconds: float
    audio_is_silent: bool  # true if an audio stream exists but carries ~no signal


class ProbeError(RuntimeError):
    pass


def _ffprobe_json(path: Path) -> dict:
    cmd = [
        ffprobe_binary(), "-v", "error",
        "-show_entries", "stream=codec_type,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError as e:
        raise ProbeError(
            "ffprobe not found. Install ffmpeg (e.g. `apt install ffmpeg`)."
        ) from e
    except subprocess.CalledProcessError as e:
        raise ProbeError(f"ffprobe failed on {path}: {e.stderr}") from e
    return json.loads(result.stdout)


def probe(path: str | Path, silence_check: bool = True,
          silence_rms_threshold: float = 0.001) -> MediaInfo:
    """Probe a file for stream types and (optionally) whether its audio is silent."""
    path = Path(path)
    if not path.exists():
        raise ProbeError(f"File not found: {path}")

    data = _ffprobe_json(path)
    streams = data.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)

    audio_is_silent = False
    if has_audio and silence_check:
        audio_is_silent = _check_silence(path, silence_rms_threshold)

    return MediaInfo(
        path=path,
        has_video=has_video,
        has_audio=has_audio,
        duration_seconds=duration,
        audio_is_silent=audio_is_silent,
    )


def _check_silence(path: Path, rms_threshold: float) -> bool:
    """Use ffmpeg's volumedetect filter to estimate whether the audio track
    carries any real signal (as opposed to a silent/empty track some editors
    attach by default)."""
    cmd = [
        ffmpeg_binary(), "-i", str(path),
        "-af", "volumedetect",
        "-vn", "-sn", "-dn",
        "-f", "null", "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stderr = result.stderr
    mean_db = None
    for line in stderr.splitlines():
        if "mean_volume:" in line:
            try:
                mean_db = float(line.split("mean_volume:")[1].strip().split(" ")[0])
            except (IndexError, ValueError):
                pass
    if mean_db is None:
        # Couldn't determine; assume not silent so we don't accidentally
        # drop real audio.
        return False
    # mean_db near -91 dB or lower is effectively digital silence.
    return mean_db <= -50.0
