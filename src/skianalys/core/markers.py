"""Timing markers on a clip: start, gates, finish, edge changes and free marks."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field, fields

MARKER_KINDS = ("start", "gate", "finish", "edge", "mark")
TIMING_KINDS = ("start", "gate", "finish")  # the points splits are measured between


@dataclass
class Marker:
    kind: str
    frame: int
    time: float  # seconds from the clip's first frame, from its real timestamps
    gate: int | None = None  # course gate number, for kind == "gate"
    label: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if self.kind not in MARKER_KINDS:
            raise ValueError(f"Unknown marker kind {self.kind!r}")
        if self.kind == "gate" and self.gate is None:
            raise ValueError("A gate marker needs a gate number")

    @property
    def name(self) -> str:
        if self.kind == "gate":
            return f"Gate {self.gate}"
        if self.kind == "mark":
            return self.label or "Mark"
        return {"start": "Start", "finish": "Finish", "edge": "Edge change"}[self.kind]

    @property
    def short(self) -> str:
        """Timeline label."""
        if self.kind == "gate":
            return str(self.gate)
        return {"start": "S", "finish": "F", "edge": "", "mark": self.label[:6] or "M"}[self.kind]

    @property
    def course_key(self) -> float | None:
        """Position along the course, to line up the same point in different runs."""
        if self.kind == "start":
            return float("-inf")
        if self.kind == "finish":
            return float("inf")
        if self.kind == "gate":
            return float(self.gate)
        return None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Marker:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def next_gate_number(markers: list[Marker], frame: int) -> int:
    """Number for a new gate at ``frame``: one after the previous gate, else one before
    the next gate, else 1."""
    gates = sorted((m for m in markers if m.kind == "gate"), key=lambda m: m.frame)
    before = [m.gate for m in gates if m.frame < frame]
    if before:
        return before[-1] + 1
    after = [m.gate for m in gates if m.frame > frame]
    return max(after[0] - 1, 1) if after else 1


def renumbered_gates(markers: list[Marker], marker: Marker, number: int) -> list[Marker]:
    """Gates from ``marker`` on, renumbered ``number``, ``number + 1``, ... in time order.

    Returns copies of the gates whose number changes (earlier gates are untouched).
    """
    gates = sorted((m for m in markers if m.kind == "gate"), key=lambda m: m.frame)
    changed = []
    for offset, gate in enumerate(g for g in gates if g.frame >= marker.frame):
        if gate.gate != number + offset:
            changed.append(Marker.from_dict({**gate.to_dict(), "gate": number + offset}))
    return changed
