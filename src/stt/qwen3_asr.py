"""Wrapper around Qwen3-ASR-1.7B / -0.6B for local speech-to-text."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.pipeline.languages import normalize_language


@dataclass
class TranscriptionResult:
    text: str
    language: Optional[str] = None
    engine: str = "qwen3-asr"


# The qwen-asr package wants full language names ("Persian"), not ISO codes.
# Our CLI/API accept short codes for convenience; translate here.
_LANGUAGE_NAME_MAP = {
    "en": "English", "fa": "Persian", "zh": "Chinese", "yue": "Cantonese",
    "ar": "Arabic", "de": "German", "fr": "French", "es": "Spanish",
    "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean",
    "ru": "Russian", "th": "Thai", "vi": "Vietnamese", "ja": "Japanese",
    "tr": "Turkish", "hi": "Hindi", "ms": "Malay", "nl": "Dutch",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "fil": "Filipino", "el": "Greek", "hu": "Hungarian",
    "mk": "Macedonian", "ro": "Romanian",
}


def _to_full_language_name(language: Optional[str]) -> Optional[str]:
    language = normalize_language(language)
    if not language:
        return None
    return _LANGUAGE_NAME_MAP.get(language.lower(), language)


class Qwen3ASREngine:
    """Lazy-loads Qwen3-ASR on first use, keeps it resident until unload()."""

    def __init__(self, checkpoint: str = "Qwen/Qwen3-ASR-0.6B",
                 dtype: str = "bfloat16", device: str = "cuda:0",
                 max_new_tokens: int = 512):
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from qwen_asr import Qwen3ASRModel

        dtype = getattr(torch, self.dtype)
        self._model = Qwen3ASRModel.from_pretrained(
            self.checkpoint,
            dtype=dtype,
            device_map=self.device,
            max_inference_batch_size=8,
            max_new_tokens=self.max_new_tokens,
        )

    def transcribe(self, audio_path: str | Path,
                    language: Optional[str] = None) -> TranscriptionResult:
        """language: force a language, e.g. 'en' or 'fa' (mapped to the full
        name the model expects). None = auto-detect."""
        self._ensure_loaded()

        results = self._model.transcribe(
            audio=str(audio_path),
            language=_to_full_language_name(language),
        )
        # transcribe() returns a list even for a single input.
        result = results[0]
        return TranscriptionResult(
            text=result.text.strip(),
            language=result.language,
            engine=f"qwen3-asr:{self.checkpoint}",
        )

    def transcribe_batch(self, audio_paths: list[str | Path],
                          language: Optional[str] = None) -> list[TranscriptionResult]:
        """Transcribe many (typically short) audio files in one call. The
        package internally sub-batches according to max_inference_batch_size,
        so this stays VRAM-bounded even with many inputs - used for
        per-segment caption transcription."""
        self._ensure_loaded()
        results = self._model.transcribe(
            audio=[str(p) for p in audio_paths],
            language=_to_full_language_name(language),
        )
        return [
            TranscriptionResult(
                text=r.text.strip(),
                language=r.language,
                engine=f"qwen3-asr:{self.checkpoint}",
            )
            for r in results
        ]

    def unload(self):
        if self._model is not None:
            del self._model
            self._model = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
