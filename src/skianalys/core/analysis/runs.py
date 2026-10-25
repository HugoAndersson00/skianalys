"""Analysing a whole clip: pose -> metrics -> turns, also straight from the files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skianalys.core.analysis.metrics import Metrics, compute_metrics, reference_angles
from skianalys.core.analysis.turns import Turn, TurnStats, find_turns, turn_stats
from skianalys.core.clipdata import ClipData
from skianalys.core.pose.processing import Pose, process
from skianalys.core.pose.track import load_track


@dataclass
class ClipAnalysis:
    pose: Pose
    times: np.ndarray  # (T,) seconds
    metrics: Metrics
    turns: list[Turn]
    stats: list[TurnStats]

    def stats_between(self, start: float, end: float, slack: float = 0.05) -> list[TurnStats]:
        """Turns lying within ``start``..``end`` seconds (e.g. a section between gates)."""
        return [
            s
            for s in self.stats
            if self.times[s.turn.start] >= start - slack and self.times[s.turn.end] <= end + slack
        ]


def analyse(pose: Pose, data: ClipData, times: np.ndarray) -> ClipAnalysis:
    """Metrics against the clip's vertical references, and turns from its edge change
    markers (or the inclination)."""
    fps = (len(times) - 1) / times[-1] if len(times) > 1 and times[-1] > 0 else 25.0
    metrics = compute_metrics(pose, reference_angles(data.drawings, len(pose)))
    edges = [m.frame for m in data.markers if m.kind == "edge"]
    turns = find_turns(metrics, fps, edges)
    return ClipAnalysis(pose, times, metrics, turns, [turn_stats(t, metrics, times) for t in turns])


def analyse_file(video: str | Path, data: ClipData) -> ClipAnalysis | None:
    """From the saved tracking next to ``video``; None if the clip isn't tracked."""
    track = load_track(video)
    if track is None:
        return None
    times = track.times
    if times is None:  # tracked before frame times were stored: read them from the video
        from skianalys.core.video import probe

        info = probe(video)
        times = np.array([info.time_of(i) for i in range(info.frame_count)])
    fps = (len(times) - 1) / times[-1] if len(times) > 1 and times[-1] > 0 else 25.0
    return analyse(process(track, fps), data, times)
