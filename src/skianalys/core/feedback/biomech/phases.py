"""Turn phases: initiation, apex (steering) and completion.

A turn runs from one edge change to the next. Its apex is where the inclination peaks.
The steering phase spans the peak (APEX_SHARE of the turn each side, but not before the
inclination reaches half its peak); initiation comes before it and completion after it,
up to the next edge change. The transition is a short window around that edge change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRANSITION_SECONDS = 0.15  # each side of an edge change
APEX_SHARE = 0.15  # the apex phase: this share of the turn on each side of the peak


@dataclass(frozen=True)
class Phases:
    start: int  # edge change that starts the turn
    end: int  # edge change that ends it
    apex: int  # frame of peak inclination
    initiation: slice
    steering: slice  # around the apex
    completion: slice
    transition: slice  # around the edge change that ends the turn

    @property
    def edge_build(self) -> float:
        """When the apex comes, as a share of the turn (0 = at the start)."""
        return (self.apex - self.start) / max(self.end - self.start, 1)


def split(inclination: np.ndarray, start: int, end: int, fps: float) -> Phases | None:
    """Phases of the turn ``start``..``end``; ``inclination`` already signed so the
    turn's lean is positive. None when the lean isn't measured in the turn."""
    lean = inclination[start : end + 1]
    if end - start < 4 or not np.isfinite(lean).any():
        return None
    apex = start + int(np.nanargmax(np.where(np.isfinite(lean), lean, -np.inf)))
    peak = float(np.nanmax(lean))
    half = np.nonzero(
        np.isfinite(lean[: apex - start + 1]) & (lean[: apex - start + 1] >= peak / 2)
    )[0]
    built = start + int(half[0]) if len(half) else apex
    margin = max(1, round(APEX_SHARE * (end - start)))
    steer_from = min(max(built, apex - margin), apex)
    steer_to = min(end, apex + margin)
    window = max(1, round(TRANSITION_SECONDS * fps))
    return Phases(
        start=start,
        end=end,
        apex=apex,
        initiation=slice(start, max(steer_from, start + 1)),
        steering=slice(steer_from, steer_to + 1),
        completion=slice(steer_to, end + 1),
        transition=slice(max(start, end - window), end + window + 1),
    )
