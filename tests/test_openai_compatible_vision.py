from __future__ import annotations

from pathlib import Path

from src.vision.openai_compatible import OpenAICompatibleVisionEngine


def test_describe_video_sends_sampled_frames_as_image_urls(monkeypatch):
    engine = OpenAICompatibleVisionEngine(
        base_url="http://example.test/v1",
        model="/home/model",
        api_key="not-needed",
        max_frames=2,
    )
    captured = {}

    monkeypatch.setattr(
        engine,
        "_sample_frame_data_urls",
        lambda video_path: ["data:image/jpeg;base64,aaa"],
    )

    def fake_chat(messages, max_tokens):
        captured["messages"] = messages
        captured["max_tokens"] = max_tokens
        return "شرح تصویری"

    monkeypatch.setattr(engine, "_chat", fake_chat)

    result = engine.describe_video(Path("video.mp4"), output_language="fa")

    assert result == "شرح تصویری"
    content = captured["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,aaa"},
    }
    assert captured["max_tokens"] == 900


def test_generate_text_uses_text_only_chat(monkeypatch):
    engine = OpenAICompatibleVisionEngine(
        base_url="http://example.test/v1",
        model="/home/model",
    )
    captured = {}

    def fake_chat(messages, max_tokens):
        captured["messages"] = messages
        captured["max_tokens"] = max_tokens
        return "context"

    monkeypatch.setattr(engine, "_chat", fake_chat)

    result = engine.generate_text("prompt", max_new_tokens=123)

    assert result == "context"
    assert captured["messages"] == [{"role": "user", "content": "prompt"}]
    assert captured["max_tokens"] == 123
