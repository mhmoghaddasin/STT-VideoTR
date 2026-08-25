from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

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
from src.pipeline.router import Router
from src.pipeline.schemas import CaptionStreamEvent, Mode, ProcessRequest, ProcessResult

app = FastAPI(title="AV Understand", version="0.1.0")

# One shared router process-wide so models load once and stay warm across requests.
_router = Router()
DEFAULT_LANGUAGE = _router.config.get("language", {}).get("default", "fa")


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


def _caption_stream(tmp_path: str, language: str | None, info=None) -> Iterator[str]:
    try:
        for event in _router.iter_caption_events(
            tmp_path, language=language, info=info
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
):
    language = normalize_language(language)
    tmp_path = await run_in_threadpool(_save_upload, file)
    try:
        info = await run_in_threadpool(_router.caption_source_info, tmp_path)
    except ValueError as e:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e)) from e

    return StreamingResponse(
        _caption_stream(tmp_path, language=language, info=info),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
