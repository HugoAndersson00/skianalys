"""Separate, atomically saved reports; existing video sidecars are never migrated."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from skianalys.core.feedback.models import FeedbackContext, SavedFeedback


def feedback_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + ".skianalys.feedback.json")


def load_feedback(video: str | Path) -> SavedFeedback | None:
    """The saved feedback; a version 1 file (image-batch findings) keeps only its setup,
    so the report is measured and analysed again. Raises ValueError on anything else
    unreadable, leaving the file untouched."""
    path = feedback_path(video)
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("Unreadable feedback file.") from exc
    if (
        isinstance(data, dict)
        and data.get("version") == 1
        and isinstance(data.get("context"), dict)
    ):
        old = data["context"]
        view = {"front_rear": "frontal", "side": "side"}.get(old.get("view"), "auto")
        try:
            context = FeedbackContext(
                discipline=old["discipline"],
                start_frame=old["start_frame"],
                end_frame=old["end_frame"],
                view=view,
                course_context=old.get("course_context", ""),
            )
        except KeyError as exc:
            raise ValueError("Incomplete feedback file.") from exc
        return SavedFeedback(context=context)
    return SavedFeedback.model_validate_json(text)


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
