from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from starlette.background import BackgroundTask

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_TMP_DIR = PROJECT_ROOT / ".tmp"
PROJECT_HF_HOME = PROJECT_ROOT / ".cache" / "huggingface"

PROJECT_TMP_DIR.mkdir(parents=True, exist_ok=True)
PROJECT_HF_HOME.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(PROJECT_TMP_DIR))
os.environ.setdefault("TEMP", str(PROJECT_TMP_DIR))
os.environ.setdefault("HF_HOME", str(PROJECT_HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_HF_HOME / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(PROJECT_HF_HOME / "transformers"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
tempfile.tempdir = str(PROJECT_TMP_DIR)

from src.pipeline.languages import normalize_language
from src.pipeline.captions import CaptionPackage, build_caption_package
from src.pipeline.router import Router
from src.pipeline.schemas import CaptionStreamEvent, Mode, ProcessRequest, ProcessResult

app = FastAPI(title="AV Understand", version="0.1.0")

# One shared router process-wide so models load once and stay warm across requests.
_router = Router()
DEFAULT_LANGUAGE = _router.config.get("language", {}).get("default", "fa")
DEFAULT_CAPTION_MODEL = "qwen3-asr-persian"
CAPTION_MODELS = {"qwen3-asr-persian", "persian-whisper"}
CAPTION_OUTPUTS = {"zip", "stream"}
UI_PATH = PROJECT_ROOT / "src" / "api" / "static" / "index.html"


def _save_upload(file: UploadFile) -> str:
    suffix = Path(file.filename or "upload").suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        return tmp.name


async def _process_upload(
    file: UploadFile,
    mode: Mode,
    language: str | None,
    output_language: str | None,
    engine: str | None = None,
) -> ProcessResult:
    tmp_path = await run_in_threadpool(_save_upload, file)
    try:
        request = ProcessRequest(
            file_path=tmp_path,
            mode=mode,
            language=normalize_language(language),
            output_language=normalize_language(output_language),
            engine=engine,
        )
        return await run_in_threadpool(_router.process, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _sse(event: CaptionStreamEvent) -> str:
    payload = event.model_dump(exclude_none=True)
    return (
        f"event: {payload['event']}\n"
        f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    )


def _cleanup_paths(*paths: str | Path) -> None:
    for path in paths:
        path = Path(path)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _caption_model(model: str | None) -> str:
    selected = (model or DEFAULT_CAPTION_MODEL).strip()
    if selected not in CAPTION_MODELS:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported captioning model. Use one of: "
                f"{', '.join(sorted(CAPTION_MODELS))}."
            ),
        )
    return selected


def _caption_output(output: str | None, output_query: str | None = None) -> str:
    selected = (output or output_query or "zip").strip().lower()
    if selected not in CAPTION_OUTPUTS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported captioning output. Use 'zip' or 'stream'.",
        )
    return selected


def _caption_stream(
    tmp_path: str,
    language: str | None,
    info=None,
    text_engine: str | None = None,
) -> Iterator[str]:
    try:
        for event in _router.iter_caption_events(
            tmp_path,
            language=language,
            info=info,
            text_engine=text_engine,
        ):
            yield _sse(event)
    except Exception as e:  # noqa: BLE001 - stream errors must be sent in-band
        yield _sse(
            CaptionStreamEvent(
                event="error",
                file_path=tmp_path,
                had_video=False,
                had_audio=False,
                duration_seconds=0.0,
                message=str(e),
            )
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _caption_segments_from_events(events: list[CaptionStreamEvent]) -> list[dict]:
    return [
        event.segment.model_dump(exclude_none=True)
        for event in events
        if event.event == "segment" and event.segment is not None
    ]


def _build_caption_zip(
    tmp_path: str,
    *,
    info,
    source_filename: str | None,
    language: str | None,
    model: str,
    output_dir: str | Path,
) -> CaptionPackage:
    events = list(
        _router.iter_caption_events(
            tmp_path,
            language=language,
            info=info,
            text_engine=model,
        )
    )
    segments = _caption_segments_from_events(events)
    return build_caption_package(
        tmp_path,
        info=info,
        segments=segments,
        output_dir=output_dir,
        source_filename=source_filename,
        language=language,
        model=model,
    )


@app.post("/process", response_model=ProcessResult)
async def process(
    file: UploadFile = File(...),
    mode: Mode = Form(Mode.AUTO),
    language: str | None = Form(DEFAULT_LANGUAGE),
    output_language: str | None = Form(DEFAULT_LANGUAGE),
    engine: str | None = Form(None),
):
    return await _process_upload(
        file=file,
        mode=mode,
        language=language,
        output_language=output_language,
        engine=engine,
    )


@app.post("/description", response_model=ProcessResult)
async def description(
    file: UploadFile = File(...),
    language: str | None = Form(DEFAULT_LANGUAGE),
    output_language: str | None = Form(DEFAULT_LANGUAGE),
    engine: str | None = Form(None),
):
    return await _process_upload(
        file=file,
        mode=Mode.DESCRIBE,
        language=language,
        output_language=output_language,
        engine=engine,
    )


@app.post("/captioning")
async def captioning(
    file: UploadFile = File(...),
    language: str | None = Form(DEFAULT_LANGUAGE),
    model: str | None = Form(DEFAULT_CAPTION_MODEL),
    output: str | None = Form(None),
    output_query: str | None = Query(None, alias="output"),
):
    language = normalize_language(language)
    model = _caption_model(model)
    output = _caption_output(output, output_query)
    tmp_path = await run_in_threadpool(_save_upload, file)
    try:
        info = await run_in_threadpool(_router.caption_source_info, tmp_path)
    except ValueError as e:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e)) from e

    if output == "zip":
        output_dir = tempfile.mkdtemp(prefix="captioning_result_")
        try:
            package = await run_in_threadpool(
                _build_caption_zip,
                tmp_path,
                info=info,
                source_filename=file.filename,
                language=language,
                model=model,
                output_dir=output_dir,
            )
        except ValueError as e:
            _cleanup_paths(tmp_path, output_dir)
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception:
            _cleanup_paths(tmp_path, output_dir)
            raise

        return FileResponse(
            package.archive_path,
            media_type="application/zip",
            filename="captioning_result.zip",
            headers={
                "X-Captioning-Model": model,
                "X-Captioning-Segment-Count": str(package.segment_count),
            },
            background=BackgroundTask(_cleanup_paths, tmp_path, output_dir),
        )

    return StreamingResponse(
        _caption_stream(tmp_path, language=language, info=info, text_engine=model),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {"status": "ok"}
