"""Resolve the ffmpeg/ffprobe binaries to call.

Normally these just need to be on PATH. But PATH edits on Windows don't
always take effect reliably (profile sync, policy overrides, etc.), so this
also honors two environment variables you can set instead of fighting PATH:

    $env:FFMPEG_BINARY  = "C:\\path\\to\\ffmpeg.exe"
    $env:FFPROBE_BINARY = "C:\\path\\to\\ffprobe.exe"

If those aren't set, falls back to plain "ffmpeg" / "ffprobe" and lets the
OS resolve them via PATH as usual.
"""
from __future__ import annotations

import os


def ffmpeg_binary() -> str:
    return os.environ.get("FFMPEG_BINARY", "ffmpeg")


def ffprobe_binary() -> str:
    return os.environ.get("FFPROBE_BINARY", "ffprobe")
