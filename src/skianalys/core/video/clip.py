"""Clip metadata, including the per-frame presentation timestamp table.

Phone footage is often variable frame rate (VFR), so time is always taken from the
real presentation timestamps (PTS), never from ``frame_index / fps``.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av

from skianalys.core.garmin.alignment import CaptureMetadata


@dataclass(frozen=True)
class ClipInfo:
    path: Path
    width: int  # as displayed, i.e. after rotation
    height: int
    rotation: int  # degrees, as reported by the display matrix (e.g. -90 for portrait phone video)
    time_base: Fraction
    pts: tuple[int, ...]  # presentation timestamps in display order, one per frame
    keyframes: tuple[int, ...] = ()  # indices of keyframes, the only places a seek can land

    capture: CaptureMetadata | None = None

    def keyframe_before(self, index: int) -> int:
        """Index of the keyframe at or before ``index`` (where decoding must start)."""
        i = bisect.bisect_right(self.keyframes, index) - 1
        return self.keyframes[i] if i >= 0 else 0

    @property
    def frame_count(self) -> int:
        return len(self.pts)

    @property
    def start_pts(self) -> int:
        return self.pts[0]

    def time_of(self, index: int) -> float:
        """Seconds from the first frame to frame ``index``."""
        return float((self.pts[index] - self.start_pts) * self.time_base)

    @property
    def duration(self) -> float:
        return self.time_of(self.frame_count - 1) if self.frame_count else 0.0

    @property
    def average_fps(self) -> float:
        if self.frame_count < 2:
            return 0.0
        return (self.frame_count - 1) / self.duration

    @property
    def is_vfr(self) -> bool:
        """True if frame intervals differ by more than 10 % from the median."""
        if self.frame_count < 3:
            return False
        deltas = sorted(b - a for a, b in zip(self.pts, self.pts[1:], strict=False))
        median = deltas[len(deltas) // 2]
        return any(abs(d - median) > 0.1 * median for d in deltas)

    def index_at(self, seconds: float) -> int:
        """Index of the last frame shown at or before ``seconds``."""
        target = self.start_pts + round(seconds / self.time_base)  # round away float error
        i = bisect.bisect_right(self.pts, target) - 1
        return min(max(i, 0), self.frame_count - 1)


def probe(path: str | Path) -> ClipInfo:
    """Read clip metadata by demuxing packets (no full decode, so it is fast)."""
    path = Path(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        packets = [
            (p.pts, p.is_keyframe) for p in container.demux(stream) if p.pts is not None and p.size
        ]
        if not packets:
            raise ValueError(f"No video frames in {path}")
        pts = sorted(dict.fromkeys(p for p, _ in packets))  # display order, no duplicates
        key_pts = {p for p, is_key in packets if is_key}

        container.seek(0)
        first = next(container.decode(stream))
        rotation = int(round(first.rotation or 0)) % 360
        if rotation > 180:
            rotation -= 360
        width, height = first.width, first.height
        if rotation in (90, -90):
            width, height = height, width

        return ClipInfo(
            path=path,
            width=width,
            height=height,
            rotation=rotation,
            time_base=stream.time_base,
            pts=tuple(pts),
            keyframes=tuple(i for i, p in enumerate(pts) if p in key_pts),
            capture=CaptureMetadata.from_tags(container.metadata, stream.metadata),
        )
