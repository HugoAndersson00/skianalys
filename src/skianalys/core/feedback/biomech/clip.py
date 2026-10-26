"""Measuring a clip's turns: tracking + clip data -> per-turn biomechanics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skianalys.core.analysis.metrics import compute_metrics, reference_angles
from skianalys.core.analysis.turns import find_turns
from skianalys.core.clipdata import ClipData
from skianalys.core.feedback.biomech.features import (
    FeatureSummary,
    TurnMeasure,
    measure_turns,
    summarise,
)
from skianalys.core.pose.processing import process
from skianalys.core.pose.ski_path import ski_path
from skianalys.core.pose.track import PoseTrack
from skianalys.core.video.motion import MIN_QUALITY


@dataclass
class BiomechRun:
    fps: float
    turns: list[TurnMeasure]
    summary: dict[str, FeatureSummary]
    boundaries: str  # "markers" (edge change markers) or "auto" (from the inclination)


def measure_clip(
    track: PoseTrack,
    data: ClipData,
    times: np.ndarray,
    start: int,
    end: int,
    view: str = "auto",
) -> BiomechRun:
    """Complete turns between frames ``start`` and ``end``, measured. ``view`` "auto"
    detects each turn's view; "frontal" or "side" sets it for every turn."""
    fps = 1 / float(np.median(np.diff(times)))
    pose = process(track, fps)
    reference = reference_angles(data.drawings, len(times))
    metrics = compute_metrics(pose, reference)
    markers = [m.frame for m in data.markers if m.kind == "edge" and start <= m.frame <= end]
    turns = [t for t in find_turns(metrics, fps, markers) if start <= t.start and t.end <= end]
    travel = None
    if track.camera is not None and track.camera_quality is not None:
        path = ski_path(pose, track.camera, track.camera_quality >= MIN_QUALITY, fps)
        travel = np.where(path.valid[:, None], path.world, np.nan)
    override = None if view == "auto" else view
    measures = measure_turns(pose, metrics, turns, times, fps, reference, travel, override)
    source = turns[0].source if turns else ("markers" if len(markers) >= 2 else "auto")
    return BiomechRun(fps, measures, summarise(measures), source)
