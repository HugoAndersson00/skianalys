"""Separate, atomically saved reports; existing video sidecars are never migrated."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from skianalys.core.feedback.models import SavedFeedback


def feedback_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + ".skianalys.feedback.json")


def load_feedback(video: str | Path) -> SavedFeedback | None:
    path = feedback_path(video)
    return (
        SavedFeedback.model_validate_json(path.read_text(encoding="utf-8"))
        if path.exists()
        else None
    )


def save_feedback(video: str | Path, saved: SavedFeedback) -> None:
    path = feedback_path(video)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(saved.model_dump_json(indent=2))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
