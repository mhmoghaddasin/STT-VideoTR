"""Decides which engines to run based on file contents + requested mode, and
fuses results when both a transcript and a visual description are needed.

Cases handled (matching the original spec):
  - sound file                          -> transcript
  - sound file, mode=describe           -> description of spoken content
  - video with sound, mode=transcribe   -> transcript (of the audio)
  - video with sound, mode=describe     -> description (dialogue + visuals fused)
  - video without sound                 -> description (visuals only)
  - captioning                          -> timestamped segment stream
  - mode=auto picks transcribe for anything with real speech, describe for
    silent video.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from src.media.extract import (
    extract_audio,
    extract_audio_slice,
    extract_video_slice,
    video_for_vlm,
)
from src.media.probe import probe
from src.pipeline.languages import is_persian, language_name, normalize_language
from src.pipeline.schemas import (
    CaptionSegment,
    CaptionStreamEvent,
    Mode,
    ProcessRequest,
    ProcessResult,
)
from src.stt.engine import STTEngine
from src.stt.transformers_whisper import TransformersWhisperEngine
from src.stt.whisper_fallback import WhisperFallbackEngine
from src.vision.openai_compatible import OpenAICompatibleVisionEngine
from src.vision.qwen3_vl import Qwen3VLEngine

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\w\u0600-\u06ff]+", re.UNICODE)
DEFAULT_DESCRIPTION_TRANSCRIPT_MAX_CHARS = 5000
DEFAULT_FUSION_TRANSCRIPT_MAX_CHARS = 6000
PERSIAN_STT_ENGINES = {
    "persian-whisper",
    "whisper-large-fa-v1",
    "transformers-whisper",
}
QWEN_STT_ENGINES = {
    "qwen3-asr",
    "qwen3-asr-persian",
    "qwen3-asr-fa",
    "persian-qwen3-asr",
}


@dataclass
class DescriptionTranscript:
    text: str
    language: str | None
    engine: str
    segments: list[dict]

SPOKEN_CONTENT_PROMPT_TEMPLATE = """Below is a timestamp-segmented transcript \
from automatic speech recognition. It may contain mistakes, poetry, song \
lyrics, or overlapping dialogue.

Transcript:
\"\"\"{transcript}\"\"\"

Write only a concise spoken-content summary. If the transcript appears to be a \
poem or recitation, say that clearly and summarize the main meaning or theme. \
If parts are unclear, mention that briefly. Do not invent details, do not \
translate line by line, and do not describe visuals."""

AUDIO_DESCRIPTION_PROMPT_TEMPLATE = """Below is a timestamp-segmented transcript \
from an audio file. It may contain automatic speech recognition mistakes, \
poetry, song lyrics, or overlapping speakers.

Transcript:
\"\"\"{transcript}\"\"\"

Write only a concise description of the audio content. Explain what is being \
said or discussed. If it is a poem or recitation, say so and summarize the main \
meaning. If parts are unclear, mention that briefly. Do not invent details."""

PERSIAN_SPOKEN_CONTENT_PROMPT_TEMPLATE = """متن زیر خروجی تشخیص گفتار از یک \
ویدئو است و ممکن است خطا، بخش نامفهوم، شعر، موسیقی یا گفتگوی همزمان داشته باشد.

متن:
\"\"\"{transcript}\"\"\"

فقط یک خلاصه کوتاه و روشن به فارسی بنویس. فقط بر اساس همین متن بنویس و جزئیات \
جدید نساز. اگر متن شعر یا دکلمه است، همین را بگو و مضمون کلی را خلاصه کن. اگر \
بخش‌هایی نامفهوم یا خراب است، کوتاه اشاره کن. حداکثر ۴ جمله بنویس."""

PERSIAN_AUDIO_DESCRIPTION_PROMPT_TEMPLATE = """متن زیر خروجی تشخیص گفتار از یک \
فایل صوتی است و ممکن است خطا، بخش نامفهوم، شعر، موسیقی یا گفتگوی همزمان داشته باشد.

متن:
\"\"\"{transcript}\"\"\"

فقط یک توصیف کوتاه و روشن از محتوای گفتار به فارسی بنویس. فقط بر اساس همین متن \
بنویس و جزئیات جدید نساز. اگر متن شعر یا دکلمه است، همین را بگو و مضمون کلی را \
خلاصه کن. اگر بخش‌هایی نامفهوم یا خراب است، کوتاه اشاره کن. حداکثر ۴ جمله بنویس."""


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def _has_repeated_run(tokens: list[str], max_allowed_run: int = 4) -> bool:
    if not tokens:
        return False
    current = tokens[0]
    run = 1
    for token in tokens[1:]:
        if token == current:
            run += 1
            if run > max_allowed_run:
                return True
        else:
            current = token
            run = 1
    return False


def _has_repeated_ngram(tokens: list[str], n: int, min_count: int = 4) -> bool:
    if len(tokens) < n * min_count:
        return False
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    gram, count = Counter(grams).most_common(1)[0]
    if count < min_count:
        return False
    return (count * n) / len(tokens) >= 0.30 and len(set(gram)) > 1


def _has_long_repeated_character(text: str, max_allowed_run: int = 12) -> bool:
    current = None
    run = 0
    for char in text:
        if char.isspace() or char in "،,.!?؟؛:":
            continue
        if char == current:
            run += 1
            if run > max_allowed_run:
                return True
        else:
            current = char
            run = 1
    return False


def _is_degenerate_text(text: str, duration_seconds: float | None = None) -> bool:
    tokens = _tokens(text)
    if len(tokens) < 6:
        return _has_long_repeated_character(text)

    if _has_long_repeated_character(text) or _has_repeated_run(tokens):
        return True

    if any(_has_repeated_ngram(tokens, n) for n in (2, 3, 4, 5)):
        return True

    unique_ratio = len(set(tokens)) / len(tokens)
    most_common_count = Counter(tokens).most_common(1)[0][1]
    if most_common_count >= 5 and most_common_count / len(tokens) >= 0.28:
        return True
    if len(tokens) >= 20 and unique_ratio <= 0.25:
        return True

    # Long silence/noise windows can make seq2seq ASR emit very dense repeated
    # text. Normal Persian speech rarely needs this many characters per second.
    if duration_seconds and duration_seconds > 0:
        if len(text.strip()) / duration_seconds > 22:
            return True

    return False


def _format_time(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _truncate_text(text: str, max_chars: int, output_language: str | None) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    suffix = (
        "\n\n[متن برای کوتاه ماندن پاسخ کوتاه شده است. خروجی کامل را از "
        "/captioning بگیرید.]"
        if language_name(output_language) == "Persian"
        else "\n\n[Text truncated to keep the response bounded. Use /captioning "
             "for the full timestamped transcript.]"
    )
    return text[:max_chars].rstrip() + suffix


def _cleanup_transcript_spacing(text: str) -> str:
    text = re.sub(r"\s+([،,.!?؟؛:])", r"\1", text)
    text = re.sub(r"([،,؛:])(?:\s*[،,؛:])+", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" \t\r\n،,؛:")


def _collapse_consecutive_token_repetitions(
    text: str,
    max_window_tokens: int = 8,
    max_unigram_repeats: int = 3,
    max_ngram_repeats: int = 2,
) -> str:
    """Collapse ASR loops while preserving the original punctuation around them."""
    matches = list(_TOKEN_RE.finditer(text))
    if not matches:
        return text.strip()

    tokens = [match.group(0).casefold() for match in matches]
    pieces: list[str] = []
    cursor = 0
    changed = False
    index = 0

    while index < len(tokens):
        collapsed = False
        max_window = min(max_window_tokens, (len(tokens) - index) // 2)
        for window_size in range(max_window, 0, -1):
            window = tokens[index:index + window_size]
            if window_size > 1 and len(set(window)) == 1:
                continue

            repeat_count = 1
            next_index = index + window_size
            while tokens[next_index:next_index + window_size] == window:
                repeat_count += 1
                next_index += window_size

            allowed_repeats = (
                max_unigram_repeats if window_size == 1 else max_ngram_repeats
            )
            if repeat_count <= allowed_repeats:
                continue

            keep_token_index = index + (window_size * allowed_repeats) - 1
            skip_token_index = index + (window_size * repeat_count) - 1
            pieces.append(text[cursor:matches[keep_token_index].end()])
            cursor = matches[skip_token_index].end()
            index = next_index
            changed = True
            collapsed = True
            break

        if not collapsed:
            index += 1

    if not changed:
        return text.strip()

    pieces.append(text[cursor:])
    return _cleanup_transcript_spacing("".join(pieces))


def _segment_key(text: str) -> str:
    return " ".join(_tokens(text))


def _similar_segment_key(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True

    left_tokens = left.split()
    right_tokens = right.split()
    # Avoid dropping real long dialogue turns just because they share common words.
    if max(len(left_tokens), len(right_tokens)) > 18:
        return False

    left_set = set(left_tokens)
    right_set = set(right_tokens)
    overlap = len(left_set & right_set) / max(1, min(len(left_set), len(right_set)))
    return overlap >= 0.85 and SequenceMatcher(None, left, right).ratio() >= 0.84


def _dedupe_consecutive_segment_texts(
    texts: list[str], max_repeats: int = 2
) -> list[str]:
    accepted: list[str] = []
    last_key = ""
    run_count = 0

    for text in texts:
        key = _segment_key(text)
        if key and _similar_segment_key(key, last_key):
            run_count += 1
            if run_count > max_repeats:
                continue
        else:
            last_key = key
            run_count = 1
        accepted.append(text)

    return accepted


def _sanitize_transcript_text(text: str) -> str:
    return _collapse_consecutive_token_repetitions(text)


def _description_config(config: dict) -> dict:
    return config.get("description", {})


def _summary_prompt(
    transcript: str, output_language: str | None, audio_only: bool
) -> str:
    output_language_name = language_name(output_language)
    if output_language_name == "Persian":
        template = (
            PERSIAN_AUDIO_DESCRIPTION_PROMPT_TEMPLATE
            if audio_only
            else PERSIAN_SPOKEN_CONTENT_PROMPT_TEMPLATE
        )
        return template.format(transcript=transcript)

    template = (
        AUDIO_DESCRIPTION_PROMPT_TEMPLATE
        if audio_only
        else SPOKEN_CONTENT_PROMPT_TEMPLATE
    )
    prompt = template.format(transcript=transcript)
    if output_language_name:
        prompt += f" Respond in {output_language_name}. Use simple, clear wording."
    return prompt


def _context_description_prompt(
    transcript: str | None,
    visual_description: str | None,
    output_language: str | None,
    audio_only: bool,
) -> str:
    output_language_name = language_name(output_language)
    transcript = transcript or ""
    visual_description = visual_description or ""

    if output_language_name == "Persian":
        if audio_only:
            return f"""از متن گفتار زیر یک شرح قابل استفاده برای پاسخ دادن به \
پرسش‌های بعدی بساز.

متن گفتار، با احتمال خطای تشخیص گفتار:
\"\"\"{transcript}\"\"\"

خروجی را فقط فارسی بنویس و متن خام را خط به خط بازنویسی نکن. هدف این است که \
خواننده بفهمد فایل صوتی درباره چیست و چه زمینه‌ای دارد.

ساختار پاسخ:
نمای کلی:
اتفاقات یا موضوعات اصلی:
افراد و نقش‌ها:
نکات قابل اتکا برای پرسش و پاسخ:
ابهام‌ها:

قواعد: جزئیات جدید نساز، کلمات خراب یا تکراری ASR را تکرار نکن، اگر چیزی \
نامطمئن است با عبارت «به نظر می‌رسد» یا «نامشخص است» بیان کن."""

        return f"""از متن گفتار و توصیف تصویری زیر یک شرح قابل استفاده برای \
پاسخ دادن به پرسش‌های بعدی درباره فیلم بساز.

متن گفتار، با احتمال خطای تشخیص گفتار:
\"\"\"{transcript}\"\"\"

توصیف تصویری، با احتمال خطای مدل بینایی:
\"\"\"{visual_description}\"\"\"

خروجی را فقط فارسی بنویس و متن خام را خط به خط بازنویسی نکن. هدف این است که \
خواننده زمینه کلی فیلم، فضای صحنه، افراد، موضوع گفتگو و رخدادهای اصلی را بفهمد.

ساختار پاسخ:
نمای کلی:
اتفاقات اصلی:
افراد و نقش‌ها:
فضا و تصویر:
نکات قابل اتکا برای پرسش و پاسخ:
ابهام‌ها:

قواعد: اگر گفتار و تصویر با هم تعارض دارند، تعارض را در بخش ابهام‌ها بگو. \
جزئیات جدید نساز. از تکرار کلمات خراب ASR خودداری کن. نقل‌قول‌ها را فقط وقتی \
بنویس که برای فهم زمینه لازم باشند."""

    language_instruction = (
        f"Write only in {output_language_name}."
        if output_language_name
        else "Write in the same language as the requested output context."
    )
    if audio_only:
        return f"""Build a QA-ready description from this ASR transcript.

ASR transcript, may contain recognition errors:
\"\"\"{transcript}\"\"\"

{language_instruction} Do not rewrite the raw transcript line by line. The goal \
is for a reader to understand the general topic, context, speakers, and useful \
facts for later question answering.

Use these headings: Overview, Main topics or events, People and roles, Reliable \
facts for QA, Unclear points. Do not invent details; mark uncertainty clearly."""

    return f"""Build a QA-ready description from this ASR transcript and visual notes.

ASR transcript, may contain recognition errors:
\"\"\"{transcript}\"\"\"

Visual notes, may contain model errors:
\"\"\"{visual_description}\"\"\"

{language_instruction} Do not rewrite the raw transcript line by line. The goal \
is for a reader to understand the film's general context, scene, people, topic \
of conversation, and important events for later question answering.

Use these headings: Overview, Main events, People and roles, Setting and visuals, \
Reliable facts for QA, Unclear points. If speech and visuals conflict, mention \
that under Unclear points. Do not invent details."""


def _visual_context_prompt(output_language: str | None) -> str:
    output_language_name = language_name(output_language)
    if output_language_name == "Persian":
        return """از فریم‌های ویدئو یک شرح قابل استفاده برای پاسخ دادن به \
پرسش‌های بعدی بساز. خروجی را فقط فارسی بنویس.

ساختار پاسخ:
نمای کلی:
صحنه‌ها، افراد و اشیا:
رخدادهای تصویری:
نکات قابل اتکا برای پرسش و پاسخ:
ابهام‌ها:

فقط بر اساس تصویر بنویس. گفتگو، نام، احساس، رابطه یا علت را حدس نزن. اگر متن \
روی تصویر واضح نیست، بگو نامشخص است."""

    language_instruction = (
        f"Write only in {output_language_name}."
        if output_language_name
        else "Write in the requested output language."
    )
    return f"""Build a QA-ready visual description from the sampled video frames. \
{language_instruction}

Use these headings: Overview, Scenes people and objects, Visual events, Reliable \
facts for QA, Unclear points.

Describe only what is visible. Do not guess dialogue, names, emotions, \
relationships, or causes. Mark unclear on-screen text as unclear."""


class Router:
    def __init__(self, config_path: str | Path | None = None):
        # AV_CONFIG_PATH lets you switch profiles (e.g. low-VRAM laptop vs
        # bigger-VRAM server) without touching code - see config/models.yaml
        # vs config/models.server.yaml.
        config_path = config_path or os.environ.get(
            "AV_CONFIG_PATH", "config/models.yaml"
        )
        self.config_path = Path(config_path).resolve()
        self.project_root = self.config_path.parent.parent
        with open(self.config_path) as f:
            self.config = yaml.safe_load(f)
        self._configure_runtime_paths()
        self._stt: STTEngine | None = None
        self._vlm: Qwen3VLEngine | OpenAICompatibleVisionEngine | None = None
        # Only one model can safely run generate() at a time on a single GPU.
        # This matters once this runs behind the API and might get concurrent
        # requests - without it, two simultaneous requests could corrupt each
        # other's generation or blow through VRAM trying to load both engines
        # at once. Cheap on a single-user CLI, essential for a shared service.
        self._gpu_lock = threading.Lock()

    def _resolve_project_path(self, value: str | None) -> str | None:
        if not value:
            return None
        path = Path(value)
        if not path.is_absolute():
            path = self.project_root / path
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _configure_runtime_paths(self) -> None:
        runtime_cfg = self.config.get("runtime", {})
        temp_dir = self._resolve_project_path(runtime_cfg.get("temp_dir"))
        hf_home = self._resolve_project_path(runtime_cfg.get("hf_home"))

        if temp_dir:
            os.environ["TMP"] = temp_dir
            os.environ["TEMP"] = temp_dir
            tempfile.tempdir = temp_dir
        if hf_home:
            os.environ["HF_HOME"] = hf_home
            os.environ["HF_HUB_CACHE"] = str(Path(hf_home) / "hub")
            os.environ["TRANSFORMERS_CACHE"] = str(Path(hf_home) / "transformers")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        fallback_cfg = self.config.get("stt", {}).get("fallback", {})
        download_root = self._resolve_project_path(fallback_cfg.get("download_root"))
        if download_root:
            fallback_cfg["download_root"] = download_root

    @property
    def stt(self) -> STTEngine:
        if self._stt is None:
            self._stt = STTEngine(self.config)
        return self._stt

    @property
    def vlm(self) -> Qwen3VLEngine | OpenAICompatibleVisionEngine:
        if self._vlm is None:
            vcfg = self.config["vision"]
            provider = vcfg.get("provider", "local-qwen3-vl")
            if provider in {"openai-compatible", "openai", "remote"}:
                self._vlm = OpenAICompatibleVisionEngine(
                    base_url=vcfg["base_url"],
                    model=vcfg["model"],
                    api_key=vcfg.get("api_key", "not-needed"),
                    max_frames=vcfg.get("max_frames", 12),
                    max_pixels=vcfg.get("max_pixels", 786432),
                    timeout_seconds=vcfg.get("timeout_seconds", 240),
                    temperature=vcfg.get("temperature", 0.0),
                )
            else:
                self._vlm = Qwen3VLEngine(
                    checkpoint=vcfg["checkpoint"], dtype=vcfg["dtype"],
                    device=vcfg["device"],
                    max_frames=vcfg.get("local_max_frames", vcfg["max_frames"]),
                    max_pixels=vcfg.get("local_max_pixels", vcfg["max_pixels"]),
                    quantization=vcfg.get("quantization", "none"),
                )
        return self._vlm

    def _vlm_engine_name(self) -> str:
        return getattr(self.vlm, "name", "qwen3-vl")

    def _effective_stt_engine(
        self, language: str | None, requested_engine: str | None
    ) -> str | None:
        if requested_engine:
            return requested_engine
        if is_persian(language):
            return self.config.get("stt", {}).get("default_engine")
        return None

    def process(self, request: ProcessRequest) -> ProcessResult:
        """Public entry point - serializes access to the GPU across concurrent
        callers (see the lock's docstring above)."""
        with self._gpu_lock:
            request = request.model_copy(
                update={
                    "language": normalize_language(request.language),
                    "output_language": normalize_language(request.output_language),
                }
            )
            return self._process_impl(request)

    def _process_impl(self, request: ProcessRequest) -> ProcessResult:
        info = self._probe(request.file_path)
        has_real_audio = info.has_audio and not info.audio_is_silent

        mode = request.mode
        if mode == Mode.AUTO:
            mode = Mode.TRANSCRIBE if has_real_audio else Mode.DESCRIBE

        if mode == Mode.TRANSCRIBE and not has_real_audio:
            raise ValueError(
                f"{request.file_path} has no usable audio track; "
                "can't transcribe. Use mode=describe instead."
            )

        if mode == Mode.TRANSCRIBE:
            return self._transcribe(request, info)

        # mode == DESCRIBE
        if info.has_video and has_real_audio:
            return self._describe_with_audio(request, info)
        elif info.has_video:
            return self._describe_visual_only(request, info)
        elif has_real_audio:
            return self._describe_audio_only(request, info)
        else:
            raise ValueError(
                f"{request.file_path} has no usable audio or video stream to describe."
            )

    def _probe(self, file_path: str | Path, silence_check: bool = True):
        media_cfg = self.config["media"]
        return probe(
            file_path,
            silence_check=silence_check,
            silence_rms_threshold=media_cfg["silence_rms_threshold"],
        )

    def caption_source_info(self, file_path: str | Path):
        info = self._probe(file_path, silence_check=False)
        if not info.has_audio:
            raise ValueError(
                f"{file_path} has no usable audio track; captioning needs speech."
            )
        return info

    def iter_caption_events(
        self,
        file_path: str | Path,
        language: str | None = None,
        info=None,
        text_engine: str | None = None,
    ) -> Iterator[CaptionStreamEvent]:
        """Yield timestamped caption events for an audio or video file.

        The stream is synchronous on purpose: callers receive segments as the
        decoder produces them, with no background job or "ready later" state.
        """
        language = normalize_language(language)
        with self._gpu_lock:
            yield from self._iter_caption_events_impl(
                file_path,
                language=language,
                info=info,
                requested_text_engine=text_engine,
            )

    def _iter_caption_events_impl(
        self,
        file_path: str | Path,
        language: str | None = None,
        info=None,
        requested_text_engine: str | None = None,
    ) -> Iterator[CaptionStreamEvent]:
        info = info or self.caption_source_info(file_path)
        audio_path = None
        cleanup_audio = False

        if info.has_video:
            audio_path = extract_audio(
                info.path, sample_rate=self.config["media"]["audio_sample_rate"]
            )
            cleanup_audio = True
        else:
            audio_path = info.path

        # Captioning needs timestamped output, so it uses faster-whisper. Free
        # any model left warm from a previous description/transcription request
        # before the timestamping model claims VRAM.
        if self._stt is not None:
            self._stt.unload()
        if self._vlm is not None:
            self._vlm.unload()

        wcfg = self.config["stt"]["fallback"]
        whisper = WhisperFallbackEngine(
            checkpoint=wcfg["checkpoint"],
            device=wcfg["device"],
            compute_type=wcfg["compute_type"],
            download_root=wcfg.get("download_root"),
        )
        text_engine = self._caption_text_engine(
            language, requested_engine=requested_text_engine
        )

        segment_count = 0
        try:
            yield CaptionStreamEvent(
                event="started",
                file_path=str(info.path),
                had_video=info.has_video,
                had_audio=info.has_audio,
                duration_seconds=info.duration_seconds,
                message="captioning started",
            )
            for raw_segment in whisper.iter_transcribe_segments(
                audio_path, language=language
            ):
                raw_segment = self._caption_text_segment(
                    raw_segment,
                    audio_path,
                    language=language,
                    text_engine=text_engine,
                )
                if raw_segment is None:
                    continue
                segment_count += 1
                yield CaptionStreamEvent(
                    event="segment",
                    file_path=str(info.path),
                    had_video=info.has_video,
                    had_audio=info.has_audio,
                    duration_seconds=info.duration_seconds,
                    segment=CaptionSegment(**raw_segment),
                )

            yield CaptionStreamEvent(
                event="completed",
                file_path=str(info.path),
                had_video=info.has_video,
                had_audio=info.has_audio,
                duration_seconds=info.duration_seconds,
                segment_count=segment_count,
                message=(
                    "captioning completed"
                    if segment_count
                    else "captioning completed with no speech segments"
                ),
            )
        finally:
            if text_engine is not None:
                text_engine.unload()
            whisper.unload()
            if cleanup_audio and audio_path is not None:
                Path(audio_path).unlink(missing_ok=True)

    def _caption_text_engine(
        self, language: str | None, requested_engine: str | None = None
    ) -> object | None:
        caption_cfg = self.config.get("captioning", {})
        engine_name = requested_engine or caption_cfg.get("text_engine")
        if engine_name in {"qwen3-asr-persian", "qwen3-asr-fa", "persian-qwen3-asr"}:
            return self.stt.qwen_persian
        if engine_name == "qwen3-asr":
            return self.stt.qwen_primary
        if engine_name not in PERSIAN_STT_ENGINES:
            return None
        if not is_persian(language):
            return None
        pcfg = self.config["stt"].get("persian")
        if not pcfg:
            return None
        return TransformersWhisperEngine(
            checkpoint=pcfg["checkpoint"],
            device=pcfg["device"],
            dtype=pcfg["dtype"],
            chunk_length_s=pcfg.get("chunk_length_s", 30),
            batch_size=pcfg.get("batch_size", 8),
        )

    def _caption_text_segment(
        self,
        raw_segment: dict,
        audio_path: Path,
        language: str | None,
        text_engine: object | None,
        raise_refinement_errors: bool = False,
    ) -> dict | None:
        raw_text = raw_segment.get("text", "").strip()
        duration = raw_segment["end"] - raw_segment["start"]
        if _is_degenerate_text(raw_text, duration_seconds=duration):
            return None

        if text_engine is None:
            return raw_segment

        chunk_path = extract_audio_slice(
            audio_path, raw_segment["start"], raw_segment["end"]
        )
        try:
            refined = text_engine.transcribe(chunk_path, language=language or "fa")
        except Exception as e:  # noqa: BLE001 - keep stream alive on refinement failures
            logger.warning(
                "Persian caption refinement failed for %.2f-%.2f (%s); "
                "using faster-whisper text.",
                raw_segment["start"],
                raw_segment["end"],
                e,
            )
            if raise_refinement_errors:
                raise
            return raw_segment
        finally:
            Path(chunk_path).unlink(missing_ok=True)

        refined_text = refined.text.strip()
        if refined_text and not _is_degenerate_text(
            refined_text, duration_seconds=duration
        ):
            raw_segment = raw_segment.copy()
            raw_segment["text"] = refined_text
            raw_segment["detected_language"] = refined.language or language or "fa"
            raw_segment["engine"] = refined.engine
        elif refined_text:
            logger.warning(
                "Rejected repetitive Persian caption refinement for %.2f-%.2f; "
                "using faster-whisper text.",
                raw_segment["start"],
                raw_segment["end"],
            )
        return raw_segment

    def _transcribe_audio_for_description(
        self, audio_path: Path, language: str | None, force_engine: str | None
    ):
        """Use segmented caption-style transcription for descriptions.

        Full-file Whisper/Qwen passes can hallucinate repetitions on longer
        clips. The timestamped path is usually more stable because it lets
        faster-whisper find speech windows first, then optionally refines each
        window with the Persian fine-tuned model.
        """
        if force_engine == "qwen3-asr-full":
            result = self.stt.transcribe(
                audio_path, language=language, force_engine="qwen3-asr"
            )
            result.text = _sanitize_transcript_text(result.text)
            return result

        wcfg = self.config["stt"]["fallback"]
        whisper = WhisperFallbackEngine(
            checkpoint=wcfg["checkpoint"],
            device=wcfg["device"],
            compute_type=wcfg["compute_type"],
            download_root=wcfg.get("download_root"),
        )
        text_engine = None
        if force_engine in PERSIAN_STT_ENGINES:
            text_engine = self._caption_text_engine(
                language or "fa", requested_engine=force_engine
            )
        elif force_engine in QWEN_STT_ENGINES:
            text_engine = self._caption_text_engine(
                language or "fa", requested_engine=force_engine
            )
        elif force_engine != "whisper":
            text_engine = self._caption_text_engine(language)

        raw_segments = []
        selected_segments = []
        detected_language = language
        engine = "faster-whisper"
        total_duration = 0.0
        try:
            for raw_segment in whisper.iter_transcribe_segments(
                audio_path, language=language
            ):
                duration = raw_segment["end"] - raw_segment["start"]
                total_duration = max(total_duration, float(raw_segment["end"]))
                raw_text = raw_segment.get("text", "").strip()
                if raw_text and not _is_degenerate_text(
                    raw_text, duration_seconds=duration
                ):
                    raw_segments.append(raw_text)

                source_segment = raw_segment
                try:
                    raw_segment = self._caption_text_segment(
                        source_segment,
                        audio_path,
                        language=language,
                        text_engine=text_engine,
                        raise_refinement_errors=True,
                    )
                except Exception:  # noqa: BLE001 - logged in _caption_text_segment
                    if text_engine is not None:
                        text_engine.unload()
                    text_engine = None
                    raw_segment = source_segment
                if raw_segment is None:
                    continue
                text = raw_segment.get("text", "").strip()
                if not text:
                    continue
                selected_segments.append(text)
                detected_language = (
                    raw_segment.get("detected_language") or detected_language
                )
                engine = raw_segment.get("engine", engine)
        finally:
            if text_engine is not None:
                text_engine.unload()
            whisper.unload()

        raw_transcript = _sanitize_transcript_text(
            " ".join(_dedupe_consecutive_segment_texts(raw_segments))
        )
        selected_transcript = _sanitize_transcript_text(
            " ".join(_dedupe_consecutive_segment_texts(selected_segments))
        )

        if (
            raw_transcript
            and selected_transcript
            and (
                _is_degenerate_text(
                    selected_transcript, duration_seconds=total_duration or None
                )
                or len(selected_transcript) > max(800, int(len(raw_transcript) * 1.8))
            )
        ):
            logger.warning(
                "Rejected repetitive refined transcript for description; "
                "using faster-whisper segment text."
            )
            selected_transcript = raw_transcript
            engine = "faster-whisper"

        if not selected_transcript:
            result = self.stt.transcribe(
                audio_path, language=language, force_engine=force_engine
            )
            result.text = _sanitize_transcript_text(result.text)
            return result

        from src.stt.qwen3_asr import TranscriptionResult

        return TranscriptionResult(
            text=selected_transcript,
            language=detected_language,
            engine=engine,
        )

    def _format_description_text(
        self,
        transcript: str | None,
        spoken_summary: str | None,
        visual_description: str | None,
        output_language: str | None,
        max_transcript_chars: int = 0,
        include_transcript: bool = True,
    ) -> str:
        if language_name(output_language) == "Persian":
            sections = []
            if transcript and include_transcript:
                sections.append(
                    "متن گفتار:\n"
                    f"{_truncate_text(transcript.strip(), max_transcript_chars, output_language)}"
                )
            if spoken_summary:
                sections.append(f"شرح کلی:\n{spoken_summary.strip()}")
            if visual_description:
                sections.append(f"توصیف تصویر:\n{visual_description.strip()}")
            return "\n\n".join(sections)

        sections = []
        if transcript and include_transcript:
            sections.append(
                "Transcript:\n"
                f"{_truncate_text(transcript.strip(), max_transcript_chars, output_language)}"
            )
        if spoken_summary:
            sections.append(f"Description:\n{spoken_summary.strip()}")
        if visual_description:
            sections.append(f"Visual description:\n{visual_description.strip()}")
        return "\n\n".join(sections)

    def _transcribe(self, request: ProcessRequest, info) -> ProcessResult:
        cleanup_audio = False
        force_engine = self._effective_stt_engine(
            request.language, request.engine
        )
        if info.has_video:
            audio_path = extract_audio(
                info.path, sample_rate=self.config["media"]["audio_sample_rate"]
            )
            cleanup_audio = True
        else:
            audio_path = info.path

        try:
            result = self.stt.transcribe(
                audio_path, language=request.language, force_engine=force_engine
            )
            return ProcessResult(
                file_path=str(info.path), kind="transcript", text=result.text,
                detected_language=result.language, engine=result.engine,
                had_video=info.has_video, had_audio=info.has_audio,
            )
        finally:
            if cleanup_audio:
                Path(audio_path).unlink(missing_ok=True)

    def _describe_visual_only(self, request: ProcessRequest, info) -> ProcessResult:
        video_path = video_for_vlm(info.path)
        description = self.vlm.describe_video(
            video_path,
            prompt=_visual_context_prompt(request.output_language),
            output_language=request.output_language,
        )
        text = self._format_description_text(
            transcript=None,
            spoken_summary=description,
            visual_description=None,
            output_language=request.output_language,
        )
        return ProcessResult(
            file_path=str(info.path), kind="description", text=text,
            detected_language=None, engine=self._vlm_engine_name(),
            had_video=info.has_video, had_audio=info.has_audio,
            raw_visual_description=description,
        )

    def _describe_with_audio(self, request: ProcessRequest, info) -> ProcessResult:
        force_engine = self._effective_stt_engine(
            request.language, request.engine
        )
        audio_path = extract_audio(
            info.path, sample_rate=self.config["media"]["audio_sample_rate"]
        )
        try:
            transcript = self._transcribe_audio_for_description(
                audio_path, request.language, force_engine
            )
        finally:
            Path(audio_path).unlink(missing_ok=True)

        # Free the STT model's VRAM before loading the VLM. On a 6GB card
        # the two can't be resident simultaneously - this isn't optional here
        # the way it might be on a bigger GPU.
        if self._stt is not None:
            self._stt.unload()

        video_path = video_for_vlm(info.path)
        visual = self.vlm.describe_video(
            video_path, output_language=request.output_language
        )

        if transcript.text.strip():
            prompt_transcript = _truncate_text(
                transcript.text,
                _description_config(self.config).get(
                    "context_prompt_transcript_max_chars",
                    self.config.get("fusion", {}).get(
                        "transcript_prompt_max_chars",
                        DEFAULT_FUSION_TRANSCRIPT_MAX_CHARS,
                    ),
                ),
                request.output_language,
            )
            prompt_visual = _truncate_text(
                visual,
                _description_config(self.config).get(
                    "context_prompt_visual_max_chars",
                    2500,
                ),
                request.output_language,
            )
            context_prompt = _context_description_prompt(
                transcript=prompt_transcript,
                visual_description=prompt_visual,
                output_language=request.output_language,
                audio_only=False,
            )
            spoken_summary = self.vlm.generate_text(
                context_prompt,
                max_new_tokens=_description_config(self.config).get(
                    "max_new_tokens",
                    self.config["fusion"]["max_new_tokens"],
                ),
            )
        else:
            spoken_summary = (
                "گفتار قابل تشخیصی پیدا نشد."
                if language_name(request.output_language) == "Persian"
                else "(no speech detected)"
            )

        description_cfg = _description_config(self.config)
        fused = self._format_description_text(
            transcript=transcript.text,
            spoken_summary=spoken_summary,
            visual_description=(
                visual if description_cfg.get("include_visual_notes_in_text") else None
            ),
            output_language=request.output_language,
            max_transcript_chars=description_cfg.get(
                "transcript_max_chars", DEFAULT_DESCRIPTION_TRANSCRIPT_MAX_CHARS
            ),
            include_transcript=description_cfg.get("include_transcript_in_text", True),
        )

        return ProcessResult(
            file_path=str(info.path), kind="description", text=fused,
            detected_language=transcript.language,
            engine=f"{transcript.engine}+{self._vlm_engine_name()}",
            had_video=info.has_video, had_audio=info.has_audio,
            raw_transcript=transcript.text, raw_visual_description=visual,
        )

    def _describe_audio_only(self, request: ProcessRequest, info) -> ProcessResult:
        force_engine = self._effective_stt_engine(
            request.language, request.engine
        )
        transcript = self._transcribe_audio_for_description(
            info.path, request.language, force_engine
        )

        if self._stt is not None:
            self._stt.unload()

        if transcript.text.strip():
            prompt_transcript = _truncate_text(
                transcript.text,
                _description_config(self.config).get(
                    "context_prompt_transcript_max_chars",
                    self.config.get("fusion", {}).get(
                        "transcript_prompt_max_chars",
                        DEFAULT_FUSION_TRANSCRIPT_MAX_CHARS,
                    ),
                ),
                request.output_language,
            )
            prompt = _context_description_prompt(
                transcript=prompt_transcript,
                visual_description=None,
                output_language=request.output_language,
                audio_only=True,
            )
            description = self.vlm.generate_text(
                prompt,
                max_new_tokens=_description_config(self.config).get(
                    "max_new_tokens",
                    self.config["fusion"]["max_new_tokens"],
                ),
            )
        else:
            output_language_name = language_name(request.output_language)
            if output_language_name == "Persian":
                description = "گفتار قابل تشخیصی در فایل صوتی پیدا نشد."
            else:
                description = "No recognizable speech was detected in the audio file."

        description_cfg = _description_config(self.config)
        text = self._format_description_text(
            transcript=transcript.text,
            spoken_summary=description,
            visual_description=None,
            output_language=request.output_language,
            max_transcript_chars=description_cfg.get(
                "transcript_max_chars", DEFAULT_DESCRIPTION_TRANSCRIPT_MAX_CHARS
            ),
            include_transcript=description_cfg.get("include_transcript_in_text", True),
        )

        return ProcessResult(
            file_path=str(info.path), kind="description", text=text,
            detected_language=transcript.language,
            engine=f"{transcript.engine}+{self._vlm_engine_name()}",
            had_video=info.has_video, had_audio=info.has_audio,
            raw_transcript=transcript.text,
        )

    def unload_all(self):
        if self._stt is not None:
            self._stt.unload()
        if self._vlm is not None:
            self._vlm.unload()
