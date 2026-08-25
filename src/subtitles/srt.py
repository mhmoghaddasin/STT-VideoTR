"""Write timestamped segments to a .srt subtitle file."""
from __future__ import annotations

from pathlib import Path


def _format_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt(segments: list[dict], path: str | Path) -> Path:
    """segments: list of {"start": float, "end": float, "text": str} (seconds).
    Writes with a UTF-8 BOM (utf-8-sig) - several Windows video players need
    the BOM to render non-Latin scripts like Persian correctly in subtitles."""
    path = Path(path)
    lines = []
    for i, seg in enumerate(segments, start=1):
        lines.append(str(i))
        lines.append(
            f"{_format_timestamp(seg['start'])} --> {_format_timestamp(seg['end'])}"
        )
        lines.append(seg["text"])
        lines.append("")  # blank line between entries
    path.write_text("\n".join(lines), encoding="utf-8-sig")
    return path
