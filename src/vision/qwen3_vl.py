"""Wrapper around Qwen3-VL for video description and general text fusion."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.pipeline.languages import language_name


DEFAULT_DESCRIBE_PROMPT = (
    "Describe only what is visible in this video. Use 4 concise bullet points: "
    "setting, people or objects, actions over time, and notable visual details. "
    "Do not guess names, backstory, dialogue, emotions, or causes that are not "
    "visibly supported. Keep the wording simple and concrete."
)

PERSIAN_DESCRIBE_PROMPT = (
    "فقط چیزهایی را که در ویدئو دیده می‌شود توصیف کن. پاسخ باید کاملا فارسی "
    "باشد و در ۴ مورد کوتاه نوشته شود: محیط، افراد یا اشیا، کارهایی که در طول "
    "ویدئو دیده می‌شود، و جزئیات مهم تصویری. نام، پیشینه، گفتگو، احساس یا علت "
    "را حدس نزن. اگر متن یا زیرنویس روی تصویر دیده می‌شود، آن را به انگلیسی "
    "ترجمه نکن."
)

class Qwen3VLEngine:
    """Lazy-loads Qwen3-VL on first use. Handles both video description and,
    for the fusion step, plain text generation (it's a strong text LLM too)."""

    def __init__(self, checkpoint: str = "Qwen/Qwen3-VL-8B-Instruct",
                 dtype: str = "auto", device: str = "auto",
                 max_frames: int = 32, max_pixels: int = 131072,
                 quantization: str = "none"):
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.device = device
        self.max_frames = max_frames
        self.max_pixels = max_pixels
        self.quantization = quantization  # "none" | "4bit" | "8bit"
        self._model = None
        self._processor = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

        quant_config = None
        if self.quantization in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            if self.quantization == "4bit":
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,  # extra ~0.4 bits/param saved
                )
            else:
                quant_config = BitsAndBytesConfig(load_in_8bit=True)

        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.checkpoint, dtype=self.dtype, device_map=self.device,
            quantization_config=quant_config,
        )
        self._processor = AutoProcessor.from_pretrained(self.checkpoint)

    def describe_video(self, video_path: str | Path,
                        prompt: Optional[str] = None,
                        output_language: Optional[str] = None) -> str:
        self._ensure_loaded()
        from qwen_vl_utils import process_vision_info

        output_language_name = language_name(output_language)
        if prompt:
            text_prompt = prompt
        elif output_language_name == "Persian":
            text_prompt = PERSIAN_DESCRIBE_PROMPT
        else:
            text_prompt = DEFAULT_DESCRIBE_PROMPT

        if output_language_name == "Persian":
            text_prompt += " تمام پاسخ را فارسی بنویس و جمله انگلیسی اضافه نکن."
        elif output_language_name:
            text_prompt += f" Respond in {output_language_name}."

        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": str(video_path),
                    "max_pixels": self.max_pixels,
                    "max_frames": self.max_frames,
                },
                {"type": "text", "text": text_prompt},
            ],
        }]
        return self._run_chat(messages)

    def generate_text(self, prompt: str, max_new_tokens: int = 400) -> str:
        """Plain text-only generation, used by the fusion step to merge a
        transcript with a visual description without loading a second LLM."""
        self._ensure_loaded()
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        return self._run_chat(messages, max_new_tokens=max_new_tokens)

    def _run_chat(self, messages: list, max_new_tokens: int = 512) -> str:
        from qwen_vl_utils import process_vision_info

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self._model.device)

        generated_ids = self._model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=5,
        )
        trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output[0].strip()

    def unload(self):
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
