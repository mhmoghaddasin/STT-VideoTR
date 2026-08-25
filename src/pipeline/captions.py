"""Generate a captioned (hardsubbed) video: get segment timing via
faster-whisper, optionally re-transcribe each segment's text with Qwen3-ASR
for better accuracy, write an SRT file, burn it into the video with ffmpeg."""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Optional

from src.media.extract import extract_audio, extract_audio_slice, burn_subtitles
from src.media.probe import probe
from src.stt.qwen3_asr import Qwen3ASREngine
from src.stt.transformers_whisper import TransformersWhisperEngine
from src.stt.whisper_fallback import WhisperFallbackEngine
from src.subtitles.srt import write_srt


def generate_captioned_video(
    video_path: str | Path, config: dict,
    language: Optional[str] = None,
    output_path: Optional[str | Path] = None,
    text_engine: str = "whisper",
) -> tuple[Path, Path, Optional[str]]:
    """Returns (captioned_video_path, srt_path, detected_language).

    text_engine:
      "whisper"   - Whisper provides both timing and text (fast, one model).
      "persian-whisper" - Whisper provides timing; vhdm/whisper-large-fa-v1
                    re-transcribes each segment for stronger Persian text.
      "qwen3-asr" - Whisper provides timing (its VAD segmentation is proven
                    and reliable); each segment's audio is then re-cut and
                    re-transcribed with Qwen3-ASR for better text accuracy.
                    Slower (loads two models, one inference call per segment)
                    but generally more accurate, and - unlike Qwen3-ASR's own
                    built-in timestamp system, which requires a separate
                    forced-aligner model limited to 11 languages - this works
                    for any language Qwen3-ASR itself supports, including
                    Persian.
    """
    video_path = Path(video_path)
    info = probe(video_path, silence_rms_threshold=config["media"]["silence_rms_threshold"])
    if not info.has_video:
        raise ValueError(f"{video_path} has no video stream - captions need a video file.")
    if not info.has_audio or info.audio_is_silent:
        raise ValueError(f"{video_path} has no usable speech to caption.")

    audio_path = extract_audio(video_path, sample_rate=config["media"]["audio_sample_rate"])

    wcfg = config["stt"]["fallback"]
    whisper = WhisperFallbackEngine(
        checkpoint=wcfg["checkpoint"],
        device=wcfg["device"],
        compute_type=wcfg["compute_type"],
        download_root=wcfg.get("download_root"),
    )
    segments, detected_language = whisper.transcribe_segments(audio_path, language=language)
    whisper.unload()

    if not segments:
        raise ValueError(f"{video_path}: no speech segments detected to caption.")

    if text_engine == "qwen3-asr":
        segments, detected_language = _retranscribe_segments_with_qwen(
            audio_path, segments, config, language=language
        )
    elif text_engine in {"persian-whisper", "whisper-large-fa-v1"}:
        segments, detected_language = _retranscribe_segments_with_persian_whisper(
            audio_path, segments, config, language=language or "fa"
        )

    srt_path = video_path.with_suffix(".srt")
    write_srt(segments, srt_path)

    output_path = Path(output_path) if output_path else video_path.with_name(
        video_path.stem + "_captioned" + video_path.suffix
    )
    burn_subtitles(video_path, srt_path, output_path)

    return output_path, srt_path, detected_language


def _retranscribe_segments_with_qwen(
    audio_path: Path, timed_segments: list[dict], config: dict,
    language: Optional[str],
) -> tuple[list[dict], Optional[str]]:
    """Cut out each Whisper-timed segment and re-transcribe its text with
    Qwen3-ASR, keeping Whisper's timing. Batches all segments into one
    transcribe_batch() call for efficiency."""
    scfg = config["stt"]["primary"]
    qwen = Qwen3ASREngine(
        checkpoint=scfg["checkpoint"], dtype=scfg["dtype"],
        device=scfg["device"], max_new_tokens=scfg["max_new_tokens"],
    )

    chunk_paths = []
    try:
        for seg in timed_segments:
            chunk_paths.append(
                extract_audio_slice(audio_path, seg["start"], seg["end"])
            )
        results = qwen.transcribe_batch(chunk_paths, language=language)
    finally:
        qwen.unload()
        for p in chunk_paths:
            Path(p).unlink(missing_ok=True)

    detected_language = results[0].language if results else None
    updated_segments = [
        {"start": seg["start"], "end": seg["end"], "text": result.text}
        for seg, result in zip(timed_segments, results)
    ]
    return updated_segments, detected_language


def _retranscribe_segments_with_persian_whisper(
    audio_path: Path, timed_segments: list[dict], config: dict,
    language: Optional[str],
) -> tuple[list[dict], Optional[str]]:
    pcfg = config["stt"]["persian"]
    engine = TransformersWhisperEngine(
        checkpoint=pcfg["checkpoint"],
        device=pcfg["device"],
        dtype=pcfg["dtype"],
        chunk_length_s=pcfg.get("chunk_length_s", 30),
        batch_size=pcfg.get("batch_size", 8),
    )

    updated_segments = []
    detected_language = language
    try:
        for seg in timed_segments:
            chunk_path = extract_audio_slice(audio_path, seg["start"], seg["end"])
            try:
                result = engine.transcribe(chunk_path, language=language)
            finally:
                Path(chunk_path).unlink(missing_ok=True)
            detected_language = result.language or detected_language
            updated_segments.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": result.text or seg["text"],
                }
            )
    finally:
        engine.unload()

    return updated_segments, detected_language


def open_with_default_player(path: str | Path) -> None:
    path = str(path)
    system = platform.system()
    if system == "Windows":
        os.startfile(path)  # noqa: S606 - intentional, user-facing convenience
    elif system == "Darwin":
        subprocess.run(["open", path])
    else:
        subprocess.run(["xdg-open", path])
