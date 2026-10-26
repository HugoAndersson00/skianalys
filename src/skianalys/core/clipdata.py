"""Everything the app stores about one clip, in a sidecar file next to the video:
``<video name>.skianalys.json`` with run details, drawings and timing markers.

The video folder is the project: comparing runs means reading the sidecars there.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from skianalys.core.annotations import Drawing
from skianalys.core.garmin.models import GarminBinding
from skianalys.core.markers import Marker
from skianalys.core.runinfo import RunInfo, guess_run_info

FORMAT_VERSION = 3  # 1: drawings; 2: run/markers; 3: optional Garmin binding
SIDECAR_SUFFIX = ".skianalys.json"
# Drawings are temporary (telestrator) except vertical references, which calibrate the
# metrics. Only those are stored; other drawings in older files are ignored.
SAVED_DRAWING_KINDS = ("vertical",)


@dataclass
class ClipData:
    run: RunInfo = field(default_factory=RunInfo)
    drawings: list[Drawing] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)

    garmin: GarminBinding | None = None

    def drawing(self, drawing_id: str) -> Drawing | None:
        return next((d for d in self.drawings if d.id == drawing_id), None)

    def marker(self, marker_id: str) -> Marker | None:
        return next((m for m in self.markers if m.id == marker_id), None)

    def is_empty(self) -> bool:
        saved = [d for d in self.drawings if d.kind in SAVED_DRAWING_KINDS]
        return not saved and not self.markers and self.garmin is None

    def to_json(self) -> str:
        data = {
            "version": FORMAT_VERSION,
            "garmin": self.garmin.to_dict() if self.garmin else None,
            "run": self.run.to_dict(),
            "drawings": [d.to_dict() for d in self.drawings if d.kind in SAVED_DRAWING_KINDS],
            "markers": [m.to_dict() for m in sorted(self.markers, key=lambda m: m.frame)],
        }
        return json.dumps(data, indent=1, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> ClipData:
        data = json.loads(text)
        version = data.get("version", 0)
        if version > FORMAT_VERSION:
            raise ValueError(f"File format version {version} is newer than this app supports")
        garmin = None
        if data.get("garmin") is not None:
            # A damaged Garmin link must not discard markers or run details.
            with suppress(ValueError, TypeError, KeyError):
                garmin = GarminBinding.from_dict(data["garmin"])
        return cls(
            garmin=garmin,
            run=RunInfo.from_dict(data.get("run", {})),
            drawings=[
                Drawing.from_dict(d)
                for d in data.get("drawings", [])
                if d.get("kind") in SAVED_DRAWING_KINDS
            ],
            markers=[Marker.from_dict(m) for m in data.get("markers", [])],
        )


def sidecar_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + SIDECAR_SUFFIX)


def video_for_sidecar(sidecar: str | Path) -> Path:
    sidecar = Path(sidecar)
    return sidecar.with_name(sidecar.name.removesuffix(SIDECAR_SUFFIX))


def load_clip_data(video: str | Path) -> ClipData:
    """Saved data for ``video``. Without a sidecar, run details are guessed from the
    filename. Raises on a corrupt file."""
    path = sidecar_path(video)
    if not path.exists():
        return ClipData(run=guess_run_info(video))
    data = ClipData.from_json(path.read_text(encoding="utf-8"))
    if data.run == RunInfo():  # saved before run details existed
        data.run = guess_run_info(video)
    return data


def save_clip_data(video: str | Path, data: ClipData) -> None:
    """Write atomically, so a crash mid-save never leaves a half-written file.
    A clip with nothing beyond the filename guesses gets no file (unless it has one)."""
    path = sidecar_path(video)
    if data.is_empty() and data.run == guess_run_info(video) and not path.exists():
        return
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data.to_json())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def clips_with_data(folder: str | Path) -> list[tuple[Path, ClipData]]:
    """(video path, data) for every readable sidecar in ``folder``."""
    result = []
    for sidecar in sorted(Path(folder).glob("*" + SIDECAR_SUFFIX)):
        try:
            data = ClipData.from_json(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, KeyError):
            continue
        video = video_for_sidecar(sidecar)
        if data.run == RunInfo():
            data.run = guess_run_info(video)
        result.append((video, data))
    return result
