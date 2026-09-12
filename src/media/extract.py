"""Pull audio and sampled frames out of a media file for the STT / VLM stages."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from src.media.binaries import ffmpeg_binary


class ExtractError(RuntimeError):
    pass


def _escape_subtitle_filter_path(path: Path) -> str:
    # ffmpeg's subtitles filter treats ':' as syntax, so Windows drive letters
    # need escaping before the path is passed into the filter expression.
    return str(path).replace("\\", "/").replace(":", "\\:")


def extract_audio(src: str | Path, sample_rate: int = 16000,
                   out_path: str | Path | None = None) -> Path:
    """Extract mono PCM WAV audio at the given sample rate. Whisper/Qwen3-ASR
    both expect 16kHz mono, which is also small and fast to move around."""
    src = Path(src)
    if out_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
    else:
        out_path = Path(out_path)

    cmd = [
        ffmpeg_binary(), "-y", "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ExtractError(f"Failed to extract audio from {src}: {result.stderr}")
    return out_path


def extract_audio_slice(audio_path: str | Path, start: float, end: float,
                         out_path: str | Path | None = None) -> Path:
    """Cut out [start, end] seconds of an already-extracted audio file. Used
    to re-transcribe individual caption segments with a different STT engine
    than the one that provided the timing."""
    audio_path = Path(audio_path)
    if out_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
    else:
        out_path = Path(out_path)

    duration = max(end - start, 0.05)  # ffmpeg dislikes a zero/negative duration
    cmd = [
        ffmpeg_binary(), "-y", "-ss", str(start), "-i", str(audio_path),
        "-t", str(duration), "-ac", "1", "-ar", "16000",
        "-acodec", "pcm_s16le", str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ExtractError(
            f"Failed to slice audio {audio_path} [{start}:{end}]: {result.stderr}"
        )
    return out_path


def extract_video_slice(src: str | Path, start: float, duration: float,
                         out_path: str | Path | None = None) -> Path:
    """Cut a short video-only MP4 slice for visual description.

    Re-encoding keeps the clip seekable and codec-stable for VLM processors.
    Audio is removed because the visual model should describe frames only.
    """
    src = Path(src)
    if out_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
    else:
        out_path = Path(out_path)

    cmd = [
        ffmpeg_binary(), "-y",
        "-ss", str(max(start, 0.0)),
        "-i", str(src),
        "-t", str(max(duration, 0.1)),
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "28",
        "-movflags", "+faststart",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ExtractError(
            f"Failed to slice video {src} [{start}:{start + duration}]: "
            f"{result.stderr}"
        )
    return out_path


def burn_subtitles(video_path: str | Path, srt_path: str | Path,
                    output_path: str | Path) -> Path:
    """Hardcode (burn in) an .srt file's captions into the video, producing a
    new video file that shows captions in any player without extra setup -
    like YouTube's captions, but baked into the pixels rather than a toggle.

    This re-encodes the video stream (captions are pixels, not a stream copy),
    so expect it to take real time on longer files - audio is stream-copied
    unchanged to keep this as fast as possible."""
    video_path, srt_path, output_path = Path(video_path), Path(srt_path), Path(output_path)

    escaped_srt = _escape_subtitle_filter_path(srt_path)

    cmd = [
        ffmpeg_binary(), "-y", "-i", str(video_path),
        "-vf", f"subtitles='{escaped_srt}'",
        "-c:a", "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ExtractError(f"Failed to burn subtitles into {video_path}: {result.stderr}")
    return output_path


def render_audio_caption_video(
    audio_path: str | Path,
    srt_path: str | Path,
    output_path: str | Path,
    size: str = "1280x720",
) -> Path:
    """Render an audio file as an MP4 with a static background and subtitles."""
    audio_path, srt_path, output_path = (
        Path(audio_path), Path(srt_path), Path(output_path)
    )
    escaped_srt = _escape_subtitle_filter_path(srt_path)
    subtitle_filter = (
        f"subtitles='{escaped_srt}':force_style="
        "'Fontsize=30,PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,Outline=2,Alignment=2,MarginV=72'"
    )

    cmd = [
        ffmpeg_binary(), "-y",
        "-f", "lavfi", "-i", f"color=c=0x111827:s={size}:r=30",
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf", subtitle_filter,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ExtractError(
            f"Failed to render captioned audio video from {audio_path}: "
            f"{result.stderr}"
        )
    return output_path


def video_for_vlm(src: str | Path) -> Path:
    """Qwen3-VL's processor can consume a video file path directly (it does
    its own frame sampling via decord/opencv internally), so for the common
    case we just hand back the original path. This wrapper exists so we have
    one place to add re-encoding/trimming later if a given container/codec
    gives the processor trouble."""
    return Path(src)
