"""Which files are videos: for the open dialogs and for files dropped on a window."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMimeData

VIDEO_SUFFIXES = (
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".mts", ".m2ts", ".ts", ".webm", ".wmv", ".3gp",
    ".mpg", ".mpeg",
)  # fmt: skip
VIDEO_FILTER = f"Video ({' '.join('*' + s for s in VIDEO_SUFFIXES)});;All files (*)"


def dropped_videos(mime: QMimeData) -> list[Path]:
    """The video files in a drag, in the order they were picked."""
    if not mime.hasUrls():
        return []
    paths = (Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile())
    return [p for p in paths if p.suffix.lower() in VIDEO_SUFFIXES]
