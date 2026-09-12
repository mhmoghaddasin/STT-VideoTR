from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from src.pipeline.captions import build_caption_package


@dataclass
class FakeMediaInfo:
    path: Path
    has_video: bool
    has_audio: bool
    duration_seconds: float
    audio_is_silent: bool = False


def _segments() -> list[dict]:
    return [
        {
            "index": 1,
            "start": 0.0,
            "end": 2.4,
            "text": "سلام دنیا",
            "detected_language": "fa",
            "engine": "qwen3-asr:Neurai/Qwen3-ASR-1.7B-Persian",
        }
    ]


def test_build_caption_package_for_video(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source video")
    output_dir = tmp_path / "out"
    info = FakeMediaInfo(
        path=source, has_video=True, has_audio=True, duration_seconds=2.4
    )

    def fake_burn_subtitles(video_path, srt_path, output_path):
        assert Path(video_path) == source
        assert Path(srt_path).name == "captions.srt"
        Path(output_path).write_bytes(b"captioned video")
        return Path(output_path)

    monkeypatch.setattr("src.pipeline.captions.burn_subtitles", fake_burn_subtitles)

    package = build_caption_package(
        source,
        info=info,
        segments=_segments(),
        output_dir=output_dir,
        source_filename="source.mp4",
        language="fa",
        model="qwen3-asr-persian",
    )

    assert package.segment_count == 1
    assert package.captioned_media_path.exists()
    assert package.segments_json_path.exists()
    assert package.srt_path.exists()

    payload = json.loads(package.segments_json_path.read_text(encoding="utf-8"))
    assert payload["input_type"] == "video"
    assert payload["model"] == "qwen3-asr-persian"
    assert payload["segments"][0]["text"] == "سلام دنیا"

    with zipfile.ZipFile(package.archive_path) as archive:
        assert sorted(archive.namelist()) == [
            "captioned_media.mp4",
            "captions.srt",
            "segments.json",
        ]


def test_build_caption_package_for_audio(monkeypatch, tmp_path):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"source audio")
    output_dir = tmp_path / "out"
    info = FakeMediaInfo(
        path=source, has_video=False, has_audio=True, duration_seconds=2.4
    )

    def fake_render_audio_caption_video(audio_path, srt_path, output_path):
        assert Path(audio_path) == source
        assert Path(srt_path).name == "captions.srt"
        Path(output_path).write_bytes(b"captioned audio video")
        return Path(output_path)

    monkeypatch.setattr(
        "src.pipeline.captions.render_audio_caption_video",
        fake_render_audio_caption_video,
    )

    package = build_caption_package(
        source,
        info=info,
        segments=_segments(),
        output_dir=output_dir,
        source_filename="source.mp3",
        language="fa",
        model="persian-whisper",
    )

    payload = json.loads(package.segments_json_path.read_text(encoding="utf-8"))
    assert payload["input_type"] == "audio"
    assert payload["model"] == "persian-whisper"
    assert package.captioned_media_path.name == "captioned_media.mp4"
