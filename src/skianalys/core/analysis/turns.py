"""Splitting a run into turns, and statistics per turn."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np

from skianalys.core.analysis.metrics import Metrics

HYSTERESIS_DEGREES = 4.0  # inclination must pass this far beyond 0 to count as a new side
MIN_TURN_SECONDS = 0.3
# Per-turn peaks are robust percentiles, so a few bad frames can't decide them.
PEAK_PERCENTILE = 90


@dataclass(frozen=True)
class Turn:
    start: int  # frame of the edge change that starts it
    end: int  # frame of the edge change that ends it
    side: str  # "left" or "right": the way the skier leans, as seen in the video
    source: str  # "markers" (edge change markers) or "auto" (from the inclination)


def edge_changes(inclination: np.ndarray, fps: float) -> list[int]:
    """Frames where the inclination changes side, ignoring wobbles within
    ±HYSTERESIS_DEGREES and anything shorter than MIN_TURN_SECONDS."""
    side, last_zero, changes = 0, None, []
    min_frames = MIN_TURN_SECONDS * fps
    previous = None
    for t, value in enumerate(inclination):
        if np.isnan(value):
            continue
        if previous is not None and np.sign(value) != np.sign(previous[1]):
            last_zero = previous[0] if abs(previous[1]) < abs(value) else t
        previous = (t, value)
        new_side = 1 if value > HYSTERESIS_DEGREES else -1 if value < -HYSTERESIS_DEGREES else 0
        if new_side and new_side != side:
            if side and last_zero is not None:
                if changes and last_zero - changes[-1] < min_frames:
                    changes.pop()  # a brief wobble to the other side and back: no turn
                else:
                    changes.append(last_zero)
            side = new_side
    return changes


def find_turns(metrics: Metrics, fps: float, edge_markers: list[int] | None = None) -> list[Turn]:
    """Complete turns, from edge change to edge change. Uses the clip's edge change
    markers when there are at least two, otherwise the inclination."""
    markers = sorted(edge_markers or [])
    source = "markers" if len(markers) >= 2 else "auto"
    edges = markers if source == "markers" else edge_changes(metrics.inclination, fps)
    turns = []
    for start, end in zip(edges, edges[1:], strict=False):
        lean = np.nanmedian(metrics.inclination[start : end + 1]) if end > start else np.nan
        side = "right" if lean > 0 else "left" if lean < 0 else "?"
        turns.append(Turn(start, end, side, source))
    return turns


@dataclass(frozen=True)
class TurnStats:
    turn: Turn
    duration: float  # seconds
    max_inclination: float  # degrees, toward the turn's inside (robust peak, see _peak)
    max_angulation: float
    min_outside_knee: float  # most bent (robust, see _low)
    min_inside_knee: float
    peak_at: float  # when the inclination peaks, as a fraction of the turn (0..1)
    coverage: float  # share of the turn's frames with reliable inclination

    def values(self) -> dict[str, float]:
        return {
            "Duration (s)": self.duration,
            "Max inclination (°)": self.max_inclination,
            "Max angulation (°)": self.max_angulation,
            "Outside knee min (°)": self.min_outside_knee,
            "Inside knee min (°)": self.min_inside_knee,
            "Peak at (% of turn)": self.peak_at * 100,
        }


def _peak(values: np.ndarray) -> float:
    """Robust maximum: the PEAK_PERCENTILE-th percentile of the finite values."""
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, PEAK_PERCENTILE)) if len(finite) else float("nan")


def _low(values: np.ndarray) -> float:
    """Robust minimum (the mirror of _peak)."""
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, 100 - PEAK_PERCENTILE)) if len(finite) else float("nan")


def turn_stats(turn: Turn, metrics: Metrics, times: np.ndarray) -> TurnStats:
    span = slice(turn.start, turn.end + 1)
    sign = 1 if turn.side == "right" else -1
    inclination = metrics.inclination[span] * sign
    if np.isfinite(inclination).any():
        peak = int(np.nanargmax(inclination))
        peak_at = peak / max(turn.end - turn.start, 1)
    else:
        peak_at = float("nan")
    return TurnStats(
        turn=turn,
        duration=float(times[turn.end] - times[turn.start]),
        max_inclination=_peak(inclination),
        max_angulation=_peak(metrics.angulation[span]),
        min_outside_knee=_low(metrics.outside_knee[span]),
        min_inside_knee=_low(metrics.inside_knee[span]),
        peak_at=peak_at,
        coverage=float(np.isfinite(inclination).mean()),
    )


def averages(stats: list[TurnStats], side: str | None = None) -> dict[str, float]:
    """Mean of each value over the turns (of one side, if given), ignoring NaN."""
    chosen = [s for s in stats if side is None or s.turn.side == side]
    result = {}
    for name in chosen[0].values() if chosen else {}:
        values = [s.values()[name] for s in chosen if np.isfinite(s.values()[name])]
        result[name] = statistics.fmean(values) if values else float("nan")
    return result
