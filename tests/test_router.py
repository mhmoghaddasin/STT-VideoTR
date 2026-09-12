"""Tests the routing decisions (which engine(s) run for which input) without
touching any real model - probe.py and the engines are monkeypatched so this
runs on CPU/no-GPU in CI."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

from src.pipeline.router import (
    Router,
    _context_description_prompt,
    _is_degenerate_text,
    _sanitize_transcript_text,
    _summary_prompt,
)
from src.pipeline.schemas import Mode, ProcessRequest
from src.stt.qwen3_asr import TranscriptionResult


@dataclass
class FakeMediaInfo:
    path: Path
    has_video: bool
    has_audio: bool
    duration_seconds: float
    audio_is_silent: bool


class FakeSTT:
    @property
    def qwen_persian(self):
        return FakeQwenPersian()

    def transcribe(self, audio_path, language=None, force_engine=None):
        return TranscriptionResult(text="hello world", language="en", engine="fake-stt")

    def unload(self):
        pass


class FakeQwenPersian:
    def transcribe(self, audio_path, language=None):
        return TranscriptionResult(
            text="متن کوئن",
            language="fa",
            engine="qwen3-asr:Neurai/Qwen3-ASR-1.7B-Persian",
        )

    def unload(self):
        pass


class FakeVLM:
    def describe_video(self, video_path, prompt=None, output_language=None):
        return "A person waves at the camera."

    def generate_text(self, prompt, max_new_tokens=400):
        return "Fused description combining speech and visuals."

    def unload(self):
        pass


class FakeWhisper:
    def __init__(
        self,
        checkpoint="medium",
        device="cpu",
        compute_type="int8",
        download_root=None,
    ):
        pass

    def iter_transcribe_segments(self, audio_path, language=None):
        yield {
            "index": 1,
            "start": 0.0,
            "end": 1.5,
            "text": "سلام دنیا",
            "detected_language": language,
            "engine": "faster-whisper",
        }

    def unload(self):
        pass


class RepeatingWhisper:
    def __init__(
        self,
        checkpoint="medium",
        device="cpu",
        compute_type="int8",
        download_root=None,
    ):
        pass

    def iter_transcribe_segments(self, audio_path, language=None):
        for index in range(6):
            yield {
                "index": index + 1,
                "start": float(index),
                "end": float(index + 1),
                "text": "آشنا",
                "detected_language": language,
                "engine": "faster-whisper",
            }

    def unload(self):
        pass


class FakePersianWhisper:
    def __init__(
        self,
        checkpoint="vhdm/whisper-large-fa-v1",
        device="cpu",
        dtype="float32",
        chunk_length_s=30,
        batch_size=8,
    ):
        pass

    def transcribe(self, audio_path, language=None):
        return TranscriptionResult(
            text="متن اصلاح شده", language="fa", engine="whisper-large-fa-v1"
        )

    def unload(self):
        pass


@pytest.fixture
def router(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).parent.parent)
    r = Router(config_path="config/models.yaml")
    r._stt = FakeSTT()
    r._vlm = FakeVLM()
    monkeypatch.setattr(
        r,
        "_transcribe_audio_for_description",
        lambda audio_path, language, force_engine: TranscriptionResult(
            text="hello world", language="en", engine="fake-stt"
        ),
    )
    monkeypatch.setattr(
        "src.pipeline.router.extract_audio",
        lambda path, sample_rate=16000: Path("/tmp/fake_audio.wav"),
    )
    monkeypatch.setattr(
        "src.pipeline.router.video_for_vlm", lambda path: Path(path)
    )
    return r


def _fake_probe(has_video, has_audio, audio_is_silent):
    def _probe(path, silence_check=True, silence_rms_threshold=0.001):
        return FakeMediaInfo(
            path=Path(path), has_video=has_video, has_audio=has_audio,
            duration_seconds=10.0, audio_is_silent=audio_is_silent,
        )
    return _probe


def test_audio_only_file_transcribes(router):
    with patch("src.pipeline.router.probe", _fake_probe(False, True, False)):
        result = router.process(ProcessRequest(file_path="x.mp3", mode=Mode.AUTO))
    assert result.kind == "transcript"
    assert result.text == "hello world"


def test_audio_only_describe_mode_summarizes_transcript(router):
    with patch("src.pipeline.router.probe", _fake_probe(False, True, False)):
        result = router.process(ProcessRequest(file_path="x.mp3", mode=Mode.DESCRIBE))
    assert result.kind == "description"
    assert result.raw_transcript == "hello world"
    assert "Transcript:" not in result.text
    assert "Fused description combining speech and visuals." in result.text


def test_video_with_sound_auto_transcribes(router):
    with patch("src.pipeline.router.probe", _fake_probe(True, True, False)):
        result = router.process(ProcessRequest(file_path="x.mp4", mode=Mode.AUTO))
    assert result.kind == "transcript"


def test_silent_video_auto_describes(router):
    with patch("src.pipeline.router.probe", _fake_probe(True, True, True)):
        result = router.process(ProcessRequest(file_path="x.mp4", mode=Mode.AUTO))
    assert result.kind == "description"
    assert "A person waves at the camera." in result.text


def test_video_with_sound_describe_mode_fuses(router):
    with patch("src.pipeline.router.probe", _fake_probe(True, True, False)):
        result = router.process(ProcessRequest(file_path="x.mp4", mode=Mode.DESCRIBE))
    assert result.kind == "description"
    assert result.engine == "fake-stt+qwen3-vl"
    assert "Fused" in result.text


def test_silent_video_cannot_transcribe(router):
    with patch("src.pipeline.router.probe", _fake_probe(True, True, True)):
        with pytest.raises(ValueError):
            router.process(ProcessRequest(file_path="x.mp4", mode=Mode.TRANSCRIBE))


def test_audio_only_describe_mode_is_allowed(router):
    with patch("src.pipeline.router.probe", _fake_probe(False, True, False)):
        result = router.process(ProcessRequest(file_path="x.mp3", mode=Mode.DESCRIBE))
    assert result.kind == "description"


def test_caption_events_stream_timestamped_segments(router):
    with (
        patch("src.pipeline.router.probe", _fake_probe(False, True, False)),
        patch("src.pipeline.router.WhisperFallbackEngine", FakeWhisper),
        patch("src.pipeline.router.TransformersWhisperEngine", FakePersianWhisper),
        patch(
            "src.pipeline.router.extract_audio_slice",
            lambda audio_path, start, end: Path("/tmp/fake_slice.wav"),
        ),
    ):
        events = list(
            router.iter_caption_events(
                "x.mp3", language="fa", text_engine="persian-whisper"
            )
        )

    assert [event.event for event in events] == ["started", "segment", "completed"]
    assert events[1].segment.text == "متن اصلاح شده"
    assert events[1].segment.engine == "whisper-large-fa-v1"
    assert events[1].segment.start == 0.0
    assert events[1].segment.end == 1.5


def test_caption_events_can_select_qwen_persian_model(router):
    with (
        patch("src.pipeline.router.probe", _fake_probe(False, True, False)),
        patch("src.pipeline.router.WhisperFallbackEngine", FakeWhisper),
        patch(
            "src.pipeline.router.extract_audio_slice",
            lambda audio_path, start, end: Path("/tmp/fake_slice.wav"),
        ),
    ):
        events = list(
            router.iter_caption_events(
                "x.mp3", language="fa", text_engine="qwen3-asr-persian"
            )
        )

    assert events[1].segment.text == "متن کوئن"
    assert events[1].segment.engine == "qwen3-asr:Neurai/Qwen3-ASR-1.7B-Persian"


def test_caption_events_auto_language_skips_persian_whisper_refinement(router):
    with (
        patch("src.pipeline.router.probe", _fake_probe(False, True, False)),
        patch("src.pipeline.router.WhisperFallbackEngine", FakeWhisper),
    ):
        events = list(
            router.iter_caption_events(
                "x.mp3", language="auto", text_engine="persian-whisper"
            )
        )

    assert events[1].segment.text == "سلام دنیا"
    assert events[1].segment.engine == "faster-whisper"


def test_sanitize_transcript_collapses_repeated_phrase():
    phrase = "من جلو بگیرم سردن این داری"
    cleaned = _sanitize_transcript_text(" ".join([phrase] * 6))

    assert cleaned.count(phrase) == 2


def test_degenerate_text_detects_low_information_loops():
    assert _is_degenerate_text("آه " * 20, duration_seconds=10)
    assert _is_degenerate_text("آشنا " * 12, duration_seconds=20)


def test_description_transcription_dedupes_cross_segment_loops(monkeypatch):
    monkeypatch.chdir(Path(__file__).parent.parent)
    r = Router(config_path="config/models.yaml")

    with patch("src.pipeline.router.WhisperFallbackEngine", RepeatingWhisper):
        result = r._transcribe_audio_for_description(
            Path("x.wav"), language="auto", force_engine=None
        )

    assert result.text == "آشنا آشنا"
    assert result.engine == "faster-whisper"


def test_forced_persian_description_uses_persian_refinement_with_auto_language(monkeypatch):
    monkeypatch.chdir(Path(__file__).parent.parent)
    r = Router(config_path="config/models.yaml")

    with (
        patch("src.pipeline.router.WhisperFallbackEngine", FakeWhisper),
        patch("src.pipeline.router.TransformersWhisperEngine", FakePersianWhisper),
        patch(
            "src.pipeline.router.extract_audio_slice",
            lambda audio_path, start, end: Path("/tmp/fake_slice.wav"),
        ),
    ):
        result = r._transcribe_audio_for_description(
            Path("x.wav"), language=None, force_engine="persian-whisper"
        )

    assert result.text == "متن اصلاح شده"
    assert result.engine == "whisper-large-fa-v1"


def test_description_text_truncates_long_transcript(router):
    router.config.setdefault("description", {})["transcript_max_chars"] = 20
    router.config["description"]["include_transcript_in_text"] = True
    router._transcribe_audio_for_description = (
        lambda audio_path, language, force_engine: TranscriptionResult(
            text="x" * 60, language="en", engine="fake-stt"
        )
    )

    with patch("src.pipeline.router.probe", _fake_probe(False, True, False)):
        result = router.process(
            ProcessRequest(
                file_path="x.mp3",
                mode=Mode.DESCRIBE,
                output_language="en",
            )
        )

    assert result.raw_transcript == "x" * 60
    assert "[Text truncated" in result.text


def test_summary_prompt_is_fully_persian_for_persian_output():
    prompt = _summary_prompt("سلام دنیا", output_language="fa", audio_only=False)

    assert "فقط یک خلاصه کوتاه" in prompt
    assert "Respond in Persian" not in prompt


def test_context_prompt_is_qa_ready_and_persian():
    prompt = _context_description_prompt(
        transcript="سلام دنیا",
        visual_description="یک کلاس درس دیده می‌شود.",
        output_language="fa",
        audio_only=False,
    )

    assert "پرسش‌های بعدی" in prompt
    assert "نکات قابل اتکا برای پرسش و پاسخ" in prompt
    assert "Build a QA-ready" not in prompt


def test_default_stt_engine_is_persian_for_persian_requests(router):
    assert router._effective_stt_engine("fa", None) == "qwen3-asr-persian"
    assert router._effective_stt_engine("en", None) is None
    assert router._effective_stt_engine("fa", "whisper") == "whisper"


def test_router_uses_remote_vlm_from_config(monkeypatch):
    monkeypatch.chdir(Path(__file__).parent.parent)
    r = Router(config_path="config/models.yaml")

    assert r.vlm.name == "openai-compatible:/home/Qwen3.5-35B-A3B-AWQ"
