from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel


class Mode(str, Enum):
    AUTO = "auto"
    TRANSCRIBE = "transcribe"
    DESCRIBE = "describe"


class ProcessRequest(BaseModel):
    file_path: str
    mode: Mode = Mode.AUTO
    language: Optional[str] = None          # force STT input language, e.g. "fa"
    output_language: Optional[str] = None   # ask description output in this language
    engine: Optional[str] = None            # force STT engine, e.g. "qwen3-asr-persian"


class ProcessResult(BaseModel):
    file_path: str
    kind: str              # "transcript" | "description"
    text: str
    detected_language: Optional[str] = None
    engine: str
    had_video: bool
    had_audio: bool
    # Only populated for the fused "video with sound -> description" path,
    # so you can see what each stage produced independently of the final fusion.
    raw_transcript: Optional[str] = None
    raw_visual_description: Optional[str] = None


class CaptionSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str
    detected_language: Optional[str] = None
    engine: str = "faster-whisper"


class CaptionStreamEvent(BaseModel):
    event: Literal["started", "segment", "completed", "error"]
    file_path: str
    had_video: bool
    had_audio: bool
    duration_seconds: float
    segment: Optional[CaptionSegment] = None
    segment_count: Optional[int] = None
    message: Optional[str] = None
