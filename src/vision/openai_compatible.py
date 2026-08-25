"""OpenAI-compatible remote model client for visual and text description."""
from __future__ import annotations

import base64
import json
import math
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from src.pipeline.languages import language_name
from src.vision.qwen3_vl import DEFAULT_DESCRIBE_PROMPT, PERSIAN_DESCRIBE_PROMPT


class OpenAICompatibleVisionEngine:
    """Uses a remote OpenAI-compatible /v1/chat/completions server.

    Video is represented as a small set of JPEG frames using the common
    `image_url` data-URL message format supported by multimodal chat servers.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        max_frames: int = 12,
        max_pixels: int = 786432,
        timeout_seconds: int = 240,
        temperature: float = 0.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_frames = max_frames
        self.max_pixels = max_pixels
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.name = f"openai-compatible:{model}"

    def describe_video(
        self,
        video_path: str | Path,
        prompt: Optional[str] = None,
        output_language: Optional[str] = None,
    ) -> str:
        output_language_name = language_name(output_language)
        if prompt:
            text_prompt = prompt
        elif output_language_name == "Persian":
            text_prompt = PERSIAN_DESCRIBE_PROMPT
        else:
            text_prompt = DEFAULT_DESCRIBE_PROMPT

        if output_language_name == "Persian":
            text_prompt += " پاسخ را فقط فارسی بنویس."
        elif output_language_name:
            text_prompt += f" Respond only in {output_language_name}."

        content: list[dict[str, Any]] = [{"type": "text", "text": text_prompt}]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": frame_url},
            }
            for frame_url in self._sample_frame_data_urls(video_path)
        )
        return self._chat(
            messages=[{"role": "user", "content": content}],
            max_tokens=900,
        )

    def generate_text(self, prompt: str, max_new_tokens: int = 400) -> str:
        return self._chat(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens,
        )

    def unload(self):
        return None

    def _chat(self, messages: list[dict[str, Any]], max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout_seconds
            ) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Remote model request failed with HTTP {e.code}: {detail}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Remote model request failed: {e.reason}") from e

        data = json.loads(body)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("Remote model returned no choices.")

        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "\n".join(
                str(part.get("text", "")).strip()
                for part in content
                if isinstance(part, dict) and part.get("text")
            ).strip()
        return str(content).strip()

    def _sample_frame_data_urls(self, video_path: str | Path) -> list[str]:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for frame sampling: {video_path}")

        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if frame_count <= 0:
                return self._sample_frames_without_count(cap)

            sample_count = min(self.max_frames, frame_count)
            if sample_count <= 1:
                frame_indices = [0]
            else:
                frame_indices = [
                    round(i * (frame_count - 1) / (sample_count - 1))
                    for i in range(sample_count)
                ]

            frames = []
            for frame_index in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if ok:
                    frames.append(self._frame_to_data_url(frame))
            if not frames:
                raise RuntimeError(f"No readable frames found in video: {video_path}")
            return frames
        finally:
            cap.release()

    def _sample_frames_without_count(self, cap) -> list[str]:
        import cv2

        frames = []
        frame_index = 0
        stride = 30
        while len(frames) < self.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % stride == 0:
                frames.append(self._frame_to_data_url(frame))
            frame_index += 1
        if not frames:
            raise RuntimeError("No readable frames found in video.")
        return frames

    def _frame_to_data_url(self, frame) -> str:
        import cv2

        height, width = frame.shape[:2]
        pixels = max(width * height, 1)
        if pixels > self.max_pixels:
            scale = math.sqrt(self.max_pixels / pixels)
            width = max(1, int(width * scale))
            height = max(1, int(height * scale))
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        ok, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
        )
        if not ok:
            raise RuntimeError("Failed to encode sampled video frame.")
        encoded = base64.b64encode(buffer).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
