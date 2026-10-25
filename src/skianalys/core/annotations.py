"""Drawings on top of a clip (lines, angles, circles, ...) and their geometry.

Points are in video pixel coordinates (the upright frame), so drawings stay put when the
view is zoomed or resized. They are stored with the clip's other data (see clipdata).
"""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field, fields

Point = tuple[float, float]

# "vertical" is a reference line along something truly vertical (a gate pole), used to
# measure lean against true vertical when the camera is tilted (see analysis.metrics).
KINDS = ("line", "arrow", "angle", "circle", "freehand", "text", "vertical")
FADE_FRAMES = 12  # outside its visible range a drawing fades out over this many frames


@dataclass
class Drawing:
    """One drawing. Point meaning depends on ``kind``:

    line, arrow, vertical: start, end | angle: first arm end, vertex, second arm end |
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
