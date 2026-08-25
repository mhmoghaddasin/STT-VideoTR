"""faster-whisper (Whisper large-v3, CTranslate2 backend) as a robust fallback
if Qwen3-ASR isn't available or errors out on a given input."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator
from typing import Optional

from src.pipeline.languages import normalize_language
from src.stt.qwen3_asr import TranscriptionResult


class WhisperFallbackEngine:
    def __init__(self, checkpoint: str = "large-v3", device: str = "cuda",
                 compute_type: str = "float16", download_root: str | None = None):
        self.checkpoint = checkpoint
        self.device = device
        self.compute_type = compute_type
        self.download_root = download_root
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from faster_whisper import WhisperModel
        if self.download_root:
            Path(self.download_root).mkdir(parents=True, exist_ok=True)
        self._model = WhisperModel(
            self.checkpoint,
            device=self.device,
            compute_type=self.compute_type,
            download_root=self.download_root,
        )

    def transcribe(self, audio_path: str | Path,
                    language: Optional[str] = None) -> TranscriptionResult:
        self._ensure_loaded()
        language = normalize_language(language)
        segments, info = self._model.transcribe(
            str(audio_path),
            language=language,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            condition_on_previous_text=False,
            repetition_penalty=1.08,
            no_repeat_ngram_size=4,
            temperature=0.0,
        )
        text = " ".join(seg.text.strip() for seg in segments)
        return TranscriptionResult(
            text=text.strip(),
            language=getattr(info, "language", language),
            engine=f"faster-whisper:{self.checkpoint}",
        )

    def transcribe_segments(self, audio_path: str | Path,
                             language: Optional[str] = None) -> tuple[list[dict], Optional[str]]:
        """Like transcribe(), but returns timestamped segments instead of one
        flat string - used for caption/subtitle generation."""
        segment_list = []
        language = normalize_language(language)
        detected_language = language
        for segment in self.iter_transcribe_segments(audio_path, language=language):
            detected_language = segment.get("detected_language") or detected_language
            segment_list.append(
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"],
                }
            )
        return segment_list, detected_language

    def iter_transcribe_segments(
        self, audio_path: str | Path, language: Optional[str] = None
    ) -> Iterator[dict]:
        """Yield timestamped speech segments as faster-whisper decodes them.

        This is the API path used for live captioning. It still needs the HTTP
        upload to finish first, but it does not wait for the whole media file
        to be transcribed before returning the first caption segment.
        """
        self._ensure_loaded()
        language = normalize_language(language)
        segments, info = self._model.transcribe(
            str(audio_path),
            language=language,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
            condition_on_previous_text=False,
            repetition_penalty=1.08,
            no_repeat_ngram_size=4,
            temperature=0.0,
        )
        detected_language = getattr(info, "language", language)
        for index, seg in enumerate(segments, start=1):
            text = seg.text.strip()
            if not text:
                continue
            yield {
                "index": index,
                "start": float(seg.start),
                "end": float(seg.end),
                "text": text,
                "detected_language": detected_language,
                "engine": f"faster-whisper:{self.checkpoint}",
            }

    def unload(self):
        if self._model is not None:
            del self._model
            self._model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
