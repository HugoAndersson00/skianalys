"""Split times within one run, turn rhythm, and comparison between runs."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from skianalys.core.markers import TIMING_KINDS, Marker


@dataclass(frozen=True)
class SplitRow:
    marker: Marker
    split: float | None  # since the previous timing point (or edge change, for edges)
    elapsed: float | None  # since the first timing point (start or first marked gate)


def split_table(markers: list[Marker]) -> list[SplitRow]:
    """All markers in time order. Timing points get split and elapsed time; edge
    changes get the turn time since the previous edge change."""
    rows = []
    first_time = previous_point = previous_edge = None
    for m in sorted(markers, key=lambda m: (m.time, m.frame)):
        split = elapsed = None
        if m.kind in TIMING_KINDS:
            if first_time is None:
                first_time = m.time
            elapsed = m.time - first_time
            split = m.time - previous_point if previous_point is not None else None
            previous_point = m.time
        elif m.kind == "edge":
            split = m.time - previous_edge if previous_edge is not None else None
            previous_edge = m.time
        rows.append(SplitRow(m, split, elapsed))
    return rows


@dataclass(frozen=True)
class TurnSummary:
    count: int  # number of complete turns (edge change to edge change)
    mean: float | None
    stdev: float | None
    times: tuple[float, ...]


def turn_summary(markers: list[Marker]) -> TurnSummary:
    edges = sorted(m.time for m in markers if m.kind == "edge")
    times = tuple(b - a for a, b in zip(edges, edges[1:], strict=False))
    return TurnSummary(
        count=len(times),
        mean=statistics.fmean(times) if times else None,
        stdev=statistics.stdev(times) if len(times) > 1 else None,
        times=times,
    )


def timed_span(markers: list[Marker]) -> tuple[Marker, Marker] | None:
    """First and last timing point, if there are at least two."""
    points = sorted((m for m in markers if m.kind in TIMING_KINDS), key=lambda m: m.time)
    return (points[0], points[-1]) if len(points) >= 2 else None


# --- comparing runs ---------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    name: str
    markers: list[Marker]

    def points(self) -> dict[float, float]:
        """Course position (start, gate number, finish) -> time in the clip."""
        return {m.course_key: m.time for m in self.markers if m.course_key is not None}


@dataclass(frozen=True)
class Comparison:
    """Runs lined up on the course points every run has.

    ``elapsed[r][i]``: run r's time from the first common point to common point i.
    ``section[r][i]``: run r's time from common point i-1 to i (None for i == 0).
    Deltas are against the best (lowest) value in the same row.
    """

    runs: tuple[Run, ...]
    keys: tuple[float, ...]
    elapsed: tuple[tuple[float, ...], ...]
    section: tuple[tuple[float | None, ...], ...]

    def label(self, i: int) -> str:
        key = self.keys[i]
        if key == float("-inf"):
            return "Start"
        if key == float("inf"):
            return "Finish"
        return f"Gate {int(key)}"

    def best_elapsed(self, i: int) -> float:
        return min(run[i] for run in self.elapsed)

    def best_section(self, i: int) -> float | None:
        values = [run[i] for run in self.section if run[i] is not None]
        return min(values) if values else None

    def elapsed_delta(self, r: int, i: int) -> float:
        return self.elapsed[r][i] - self.best_elapsed(i)

    def section_delta(self, r: int, i: int) -> float | None:
        value, best = self.section[r][i], self.best_section(i)
        return None if value is None or best is None else value - best

    @property
    def total_order(self) -> list[int]:
        """Run indices from fastest to slowest over the common part of the course."""
        return sorted(range(len(self.runs)), key=lambda r: self.elapsed[r][-1])


def compare(runs: list[Run]) -> Comparison | None:
    """None unless every run has at least two course points in common."""
    if not runs:
        return None
    common = set.intersection(*(set(run.points()) for run in runs))
    keys = tuple(sorted(common))
    if len(keys) < 2:
        return None
    elapsed, section = [], []
    for run in runs:
        points = run.points()
        times = [points[k] for k in keys]
        elapsed.append(tuple(t - times[0] for t in times))
        section.append((None, *(b - a for a, b in zip(times, times[1:], strict=False))))
    return Comparison(tuple(runs), keys, tuple(elapsed), tuple(section))


def sync_points(a: list[Marker], b: list[Marker]) -> list[tuple[str, float, float]]:
    """Moments two runs share, to line them up: (name, time in A, time in B) for each
    course point both have (start, gates, finish), then the clips' first frames."""
    points_a = {m.course_key: m for m in a if m.course_key is not None}
    points_b = {m.course_key: m for m in b if m.course_key is not None}
    common = sorted(set(points_a) & set(points_b))
    shared = [(points_a[k].name, points_a[k].time, points_b[k].time) for k in common]
    return [*shared, ("Clip start", 0.0, 0.0)]
