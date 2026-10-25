"""Drawings on top of a clip (lines, angles, circles, ...) and their storage.

Points are in video pixel coordinates (the upright frame), so drawings stay put when the
view is zoomed or resized. Drawings are stored per clip in a sidecar file next to the
video: ``<video name>.skianalys.json``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

Point = tuple[float, float]

KINDS = ("line", "arrow", "angle", "circle", "freehand", "text")
FADE_FRAMES = 12  # outside its visible range a drawing fades out over this many frames
FORMAT_VERSION = 1
SIDECAR_SUFFIX = ".skianalys.json"


@dataclass
class Drawing:
    """One drawing. Point meaning depends on ``kind``:

    line, arrow: start, end | angle: first arm end, vertex, second arm end |
    circle: centre, a point on the rim | freehand: the path | text: top-left anchor
    """

    kind: str
    points: list[Point]
    frame: int  # frame the drawing was made on
    start: int | None = None  # fully visible from this frame (None: from the start)
    end: int | None = None  # ... up to and including this frame (None: to the end)
    color: str = "#ff3b30"
    width: float = 3.0
    text: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"Unknown drawing kind {self.kind!r}")
        self.points = [(float(x), float(y)) for x, y in self.points]

    def opacity_at(self, index: int) -> float:
        """1 inside the visible range, fading linearly to 0 over FADE_FRAMES outside it."""
        if self.start is not None and index < self.start:
            gap = self.start - index
        elif self.end is not None and index > self.end:
            gap = index - self.end
        else:
            return 1.0
        return max(0.0, 1.0 - gap / (FADE_FRAMES + 1))

    def editable_at(self, index: int) -> bool:
        return self.opacity_at(index) == 1.0

    def move_by(self, dx: float, dy: float) -> None:
        self.points = [(x + dx, y + dy) for x, y in self.points]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["points"] = [list(p) for p in self.points]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Drawing:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


# --- geometry ---------------------------------------------------------------------------


def angle_degrees(a: Point, vertex: Point, c: Point) -> float:
    """Angle a-vertex-c in degrees, 0..180. 0 if an arm has zero length."""
    ax, ay = a[0] - vertex[0], a[1] - vertex[1]
    cx, cy = c[0] - vertex[0], c[1] - vertex[1]
    if (ax == 0 and ay == 0) or (cx == 0 and cy == 0):
        return 0.0
    return math.degrees(abs(math.atan2(ax * cy - ay * cx, ax * cx + ay * cy)))


def segment_distance(p: Point, a: Point, b: Point) -> float:
    """Distance from p to the segment a-b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2
    t = min(max(t, 0.0), 1.0)
    return math.dist(p, (a[0] + t * dx, a[1] + t * dy))


def distance_to(drawing: Drawing, p: Point) -> float:
    """Distance from p to the drawing's strokes (text boxes are hit-tested by the UI)."""
    pts = drawing.points
    if drawing.kind == "circle":
        return abs(math.dist(p, pts[0]) - math.dist(pts[0], pts[1]))
    if drawing.kind == "text":
        return math.inf
    if len(pts) == 1:
        return math.dist(p, pts[0])
    return min(segment_distance(p, a, b) for a, b in zip(pts, pts[1:], strict=False))


def snap_direction(origin: Point, p: Point, step_degrees: float = 45) -> Point:
    """Move p so that origin->p points in a multiple of ``step_degrees`` (keeps length)."""
    dx, dy = p[0] - origin[0], p[1] - origin[1]
    length = math.hypot(dx, dy)
    angle = math.radians(round(math.degrees(math.atan2(dy, dx)) / step_degrees) * step_degrees)
    return (origin[0] + length * math.cos(angle), origin[1] + length * math.sin(angle))


# --- collection and storage -------------------------------------------------------------


@dataclass
class Annotations:
    drawings: list[Drawing] = field(default_factory=list)

    def get(self, drawing_id: str) -> Drawing | None:
        return next((d for d in self.drawings if d.id == drawing_id), None)

    def to_json(self) -> str:
        data = {"version": FORMAT_VERSION, "drawings": [d.to_dict() for d in self.drawings]}
        return json.dumps(data, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Annotations:
        data = json.loads(text)
        version = data.get("version", 0)
        if version > FORMAT_VERSION:
            raise ValueError(f"File format version {version} is newer than this app supports")
        return cls([Drawing.from_dict(d) for d in data.get("drawings", [])])


def sidecar_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + SIDECAR_SUFFIX)


def load_annotations(video: str | Path) -> Annotations:
    """Drawings saved for ``video``; empty if there are none. Raises on a corrupt file."""
    path = sidecar_path(video)
    if not path.exists():
        return Annotations()
    return Annotations.from_json(path.read_text(encoding="utf-8"))


def save_annotations(video: str | Path, annotations: Annotations) -> None:
    """Write atomically, so a crash mid-save never leaves a half-written file."""
    path = sidecar_path(video)
    if not annotations.drawings and not path.exists():
        return
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(annotations.to_json())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
