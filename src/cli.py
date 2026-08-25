from __future__ import annotations

import json as json_lib
import logging

import typer
from rich.console import Console

from src.pipeline.router import Router
from src.pipeline.schemas import Mode, ProcessRequest

app = typer.Typer(add_completion=False, help="Local audio/video -> text pipeline.")
console = Console()


def _run(file_path: str, mode: Mode, language: str | None,
         output_language: str | None, as_json: bool, low_memory: bool,
         engine: str | None = None):
    router = Router()
    request = ProcessRequest(
        file_path=file_path, mode=mode, language=language,
        output_language=output_language, engine=engine,
    )
    result = router.process(request)

    if low_memory:
        router.unload_all()

    if as_json:
        console.print_json(json_lib.dumps(result.model_dump()))
    else:
        console.print(f"[bold]{result.kind}[/bold] (engine: {result.engine})")
        if result.detected_language:
            console.print(f"[dim]detected language: {result.detected_language}[/dim]")
        console.print()
        console.print(result.text)

        if result.raw_transcript is not None:
            console.print()
            console.print("[dim]--- raw transcript (pre-fusion) ---[/dim]")
            console.print(f"[dim]{result.raw_transcript or '(empty - no speech detected)'}[/dim]")
        if result.raw_visual_description is not None:
            console.print()
            console.print("[dim]--- raw visual description (pre-fusion) ---[/dim]")
            console.print(f"[dim]{result.raw_visual_description}[/dim]")


@app.command()
def transcribe(
    file_path: str,
    language: str = typer.Option(
        "fa", help="Input language, e.g. 'fa', 'en', or 'auto' to detect."
    ),
    engine: str = typer.Option(
        None, help="Force STT engine: 'qwen3-asr-persian', 'persian-whisper', "
                    "'qwen3-asr', or 'whisper'. "
                    "Default: use the configured engine for the input language. "
                    "Useful for A/B comparing accuracy on a given file/language."
    ),
    json: bool = typer.Option(False, "--json", help="Output as JSON."),
    low_memory: bool = typer.Option(
        False, "--low-memory", help="Unload models from GPU after running."
    ),
):
    """Transcribe an audio file or a video file that has speech."""
    _run(file_path, Mode.TRANSCRIBE, language, None, json, low_memory, engine=engine)


@app.command()
def describe(
    file_path: str,
    include_audio: bool = typer.Option(
        False, "--include-audio",
        help="Also transcribe and fold dialogue into the description "
             "(for video with sound; ignored for silent video).",
    ),
    output_language: str = typer.Option(
        "fa", help="Language for the generated description, e.g. 'fa', 'en'."
    ),
    language: str = typer.Option(
        "fa", help="Input speech language, e.g. 'fa', 'en', or 'auto' to detect."
    ),
    json: bool = typer.Option(False, "--json", help="Output as JSON."),
    low_memory: bool = typer.Option(
        False, "--low-memory", help="Unload models from GPU after running."
    ),
):
    """Describe a video (silent, or with sound via --include-audio)."""
    mode = Mode.DESCRIBE
    # include_audio is implicit for describe mode; router auto-detects
    # whether there's real audio to fold in, so no extra flag needed downstream.
    _run(file_path, mode, language, output_language, json, low_memory)


@app.command()
def caption(
    file_path: str,
    language: str = typer.Option(
        "fa", help="Input language, e.g. 'fa', 'en', or 'auto' to detect."
    ),
    engine: str = typer.Option(
        "persian-whisper", help="'persian-whisper' (default for Persian), "
                         "'whisper' (fast, one model), or 'qwen3-asr' (Whisper "
                         "provides timing and another model re-transcribes each "
                         "segment's text - slower, loads two models)."
    ),
    output: str = typer.Option(
        None, help="Output path for the captioned video. "
                    "Default: <name>_captioned.<ext> next to the source file."
    ),
    open_video: bool = typer.Option(
        True, "--open/--no-open",
        help="Open the captioned video in your default player when done."
    ),
):
    """Generate YouTube-style burned-in captions for a video and play it.

    Segment timing always comes from faster-whisper's VAD (proven, reliable).
    With --engine qwen3-asr, each segment's text is then re-transcribed with
    Qwen3-ASR for better accuracy - unlike Qwen3-ASR's own built-in timestamp
    system (which needs a forced-aligner model limited to 11 languages), this
    works for any language Qwen3-ASR supports, Persian included."""
    from src.pipeline.captions import generate_captioned_video, open_with_default_player
    from src.pipeline.router import Router

    router = Router()
    console.print(f"[dim]Generating captions (engine: {engine})...[/dim]")
    captioned_path, srt_path, detected_language = generate_captioned_video(
        file_path, router.config, language=language, output_path=output,
        text_engine=engine,
    )
    console.print(f"[bold]Captioned video:[/bold] {captioned_path}")
    console.print(f"[dim]Subtitle file: {srt_path}[/dim]")
    if detected_language:
        console.print(f"[dim]Detected language: {detected_language}[/dim]")

    if open_video:
        console.print("[dim]Opening in your default player...[/dim]")
        open_with_default_player(captioned_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
