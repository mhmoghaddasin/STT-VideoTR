"""Transformers Whisper engine for Hugging Face fine-tuned Whisper checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.pipeline.languages import is_persian, normalize_language
from src.stt.qwen3_asr import TranscriptionResult


class TransformersWhisperEngine:
    """Lazy-load a Hugging Face Whisper ASR pipeline.

    This is used for Persian fine-tuned checkpoints such as
    vhdm/whisper-large-fa-v1, which are Transformers models rather than
    CTranslate2/faster-whisper model directories.
    """

    def __init__(
        self,
        checkpoint: str = "vhdm/whisper-large-fa-v1",
        device: str = "cuda:0",
        dtype: str = "float16",
        chunk_length_s: int = 30,
        batch_size: int = 8,
    ):
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.chunk_length_s = chunk_length_s
        self.batch_size = batch_size
        self._pipe = None

    def _ensure_loaded(self):
        if self._pipe is not None:
            return

        import torch
        from transformers import (
            AutoModelForSpeechSeq2Seq,
            AutoProcessor,
            pipeline,
        )

        pipeline_device = self.device
        torch_dtype = getattr(torch, self.dtype)
        if self.device == "cpu" or (
            self.device.startswith("cuda") and not torch.cuda.is_available()
        ):
            pipeline_device = "cpu"
            if self.dtype in {"float16", "bfloat16"}:
                torch_dtype = torch.float32

        processor = AutoProcessor.from_pretrained(self.checkpoint)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.checkpoint,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )

        if pipeline_device == "cpu":
            model.to("cpu")
        else:
            model.to(pipeline_device)

        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=pipeline_device,
        )

    def transcribe(
        self, audio_path: str | Path, language: Optional[str] = None
    ) -> TranscriptionResult:
        self._ensure_loaded()

        language = normalize_language(language)
        generate_kwargs = {
            "task": "transcribe",
            "do_sample": False,
            "num_beams": 1,
            "condition_on_prev_tokens": False,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 4,
        }
        if language:
            generate_kwargs["language"] = "fa" if is_persian(language) else language

        result = self._pipe(
            str(audio_path),
            chunk_length_s=self.chunk_length_s,
            batch_size=self.batch_size,
            generate_kwargs=generate_kwargs,
        )
        detected_language = "fa" if is_persian(language) else language
        return TranscriptionResult(
            text=result.get("text", "").strip(),
            language=detected_language,
            engine="whisper-large-fa-v1",
        )

    def unload(self):
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
