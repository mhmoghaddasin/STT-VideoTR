"""Public STT entry point: try Qwen3-ASR, fall back to faster-whisper on failure."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from src.pipeline.languages import is_persian, normalize_language
from src.stt.qwen3_asr import Qwen3ASREngine, TranscriptionResult
from src.stt.transformers_whisper import TransformersWhisperEngine
from src.stt.whisper_fallback import WhisperFallbackEngine

logger = logging.getLogger(__name__)


class STTEngine:
    def __init__(self, config: dict):
        primary_cfg = config["stt"]["primary"]
        fallback_cfg = config["stt"]["fallback"]
        self._persian_cfg = config["stt"].get("persian")
        self._qwen_persian_cfg = config["stt"].get("qwen_persian")

        self._primary = Qwen3ASREngine(
            checkpoint=primary_cfg["checkpoint"],
            dtype=primary_cfg["dtype"],
            device=primary_cfg["device"],
            max_new_tokens=primary_cfg["max_new_tokens"],
        )
        self._fallback = WhisperFallbackEngine(
            checkpoint=fallback_cfg["checkpoint"],
            device=fallback_cfg["device"],
            compute_type=fallback_cfg["compute_type"],
            download_root=fallback_cfg.get("download_root"),
        )
        self._persian: TransformersWhisperEngine | None = None
        self._qwen_persian: Qwen3ASREngine | None = None

    @property
    def persian(self) -> TransformersWhisperEngine:
        if not self._persian_cfg:
            raise RuntimeError("Persian Whisper STT is not configured.")
        if self._persian is None:
            self._persian = TransformersWhisperEngine(
                checkpoint=self._persian_cfg["checkpoint"],
                device=self._persian_cfg["device"],
                dtype=self._persian_cfg["dtype"],
                chunk_length_s=self._persian_cfg.get("chunk_length_s", 30),
                batch_size=self._persian_cfg.get("batch_size", 8),
            )
        return self._persian

    @property
    def qwen_persian(self) -> Qwen3ASREngine:
        cfg = self._qwen_persian_cfg or self._primary_config()
        if self._qwen_persian is None:
            self._qwen_persian = Qwen3ASREngine(
                checkpoint=cfg["checkpoint"],
                dtype=cfg["dtype"],
                device=cfg["device"],
                max_new_tokens=cfg["max_new_tokens"],
            )
        return self._qwen_persian

    @property
    def qwen_primary(self) -> Qwen3ASREngine:
        return self._primary

    def _primary_config(self) -> dict:
        return {
            "checkpoint": self._primary.checkpoint,
            "dtype": self._primary.dtype,
            "device": self._primary.device,
            "max_new_tokens": self._primary.max_new_tokens,
        }

    def transcribe(self, audio_path: str | Path,
                    language: Optional[str] = None,
                    force_engine: Optional[str] = None) -> TranscriptionResult:
        """force_engine: None (default: try Qwen3-ASR, fall back to Whisper
        only on error) | "persian-whisper" | "qwen3-asr" | "whisper"
        (skip the others entirely, useful for A/B comparing engines on the
        same file)."""
        language = normalize_language(language)

        if force_engine in {
            "persian-whisper",
            "whisper-large-fa-v1",
            "transformers-whisper",
        }:
            return self.persian.transcribe(audio_path, language=language or "fa")
        if force_engine in {
            "qwen3-asr-persian",
            "qwen3-asr-fa",
            "persian-qwen3-asr",
        }:
            return self.qwen_persian.transcribe(
                audio_path, language=language or "fa"
            )
        if force_engine == "whisper":
            return self._fallback.transcribe(audio_path, language=language)
        if force_engine == "qwen3-asr":
            return self._primary.transcribe(audio_path, language=language)

        if is_persian(language) and self._persian_cfg:
            try:
                return self.persian.transcribe(audio_path, language=language)
            except Exception as e:  # noqa: BLE001 - fallback boundary
                logger.warning(
                    "Persian Whisper failed (%s); falling back to Qwen3-ASR.", e
                )
                if self._persian is not None:
                    self._persian.unload()

        try:
            return self._primary.transcribe(audio_path, language=language)
        except Exception as e:  # noqa: BLE001 - deliberately broad, this is a fallback boundary
            logger.warning(
                "Qwen3-ASR failed (%s); falling back to faster-whisper.", e
            )
            # Free whatever the primary managed to allocate before the fallback
            # model claims its own VRAM - on a 6GB card these must not overlap.
            self._primary.unload()
            return self._fallback.transcribe(audio_path, language=language)

    def unload(self):
        if self._persian is not None:
            self._persian.unload()
        if self._qwen_persian is not None:
            self._qwen_persian.unload()
        self._primary.unload()
        self._fallback.unload()
