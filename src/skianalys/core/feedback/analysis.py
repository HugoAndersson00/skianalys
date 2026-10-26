"""From tracking to a report: measured turns, the measured coaching, an input
fingerprint, and what an AI request would send and cost."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from skianalys.core.clipdata import ClipData
from skianalys.core.feedback.biomech.clip import BiomechRun, measure_clip
from skianalys.core.feedback.biomech.report import measured_report
from skianalys.core.feedback.biomech.rules import knowledge
from skianalys.core.feedback.coach import MAX_COACH_TOKENS, MAX_TURNS
from skianalys.core.feedback.models import (
    ANALYSIS_VERSION,
    PROMPT_VERSION,
    FeedbackContext,
    FeedbackReport,
    TurnRow,
)
from skianalys.core.pose.track import PoseTrack

TEXT_TOKENS = 6000  # the JSON payload: measurements, candidates and knowledge
IMAGE_TOKENS = 1200  # a high-detail crop or context image, generously


def validate_track(track: PoseTrack, times: np.ndarray, context: FeedbackContext) -> None:
    if len(track) != len(times) or context.end_frame >= len(times):
        raise ValueError(
            "Tracking does not match the selected video frames. Track the skier again."
        )
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Feedback needs increasing, finite video timestamps.")


def knowledge_digest() -> str:
    return hashlib.sha256(json.dumps(knowledge(), sort_keys=True).encode()).hexdigest()


def fingerprint(
    video: str | Path,
    track: PoseTrack | None,
    data: ClipData,
    times: np.ndarray,
    context: FeedbackContext,
    model: str,
) -> str:
    """No athlete identity, transient drawings, credentials or Garmin data in this key."""
    stat = Path(video).stat()
    payload = {
        "video": [stat.st_size, stat.st_mtime_ns],
        "context": context.model_dump(),
        "markers": [[m.kind, m.frame, m.gate] for m in data.markers if m.kind in ("gate", "edge")],
        "verticals": [[d.frame, d.points] for d in data.drawings if d.kind == "vertical"],
        "versions": [ANALYSIS_VERSION, PROMPT_VERSION, knowledge_digest(), model],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(times).tobytes())
    if track is not None:
        for array in (track.keypoints, track.scores, track.source, track.boxes):
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def turn_rows(run: BiomechRun, times: np.ndarray) -> list[TurnRow]:
    return [
        TurnRow(
            number=m.number,
            start_frame=m.start,
            end_frame=m.end,
            apex_frame=m.phases.apex,
            start_time=float(times[m.start]),
            end_time=float(times[m.end]),
            side=m.side,
            view=m.view.view,
            view_confident=m.view.confident,
            coverage=round(m.coverage, 3),
            values={k: round(v, 4) if np.isfinite(v) else None for k, v in m.values.items()},
        )
        for m in run.turns
    ]


def make_report(
    video, track: PoseTrack, data: ClipData, times: np.ndarray, context: FeedbackContext, model: str
) -> tuple[FeedbackReport, BiomechRun]:
    """The measured report for the selection, and the measurements behind it (which an
    AI request needs for its key frames)."""
    validate_track(track, times, context)
    run = measure_clip(track, data, times, context.start_frame, context.end_frame, context.view)
    report = FeedbackReport(
        context=context,
        fingerprint=fingerprint(video, track, data, times, context, model),
        knowledge_version=knowledge()["version"],
        boundaries=run.boundaries,
        turns=turn_rows(run, times),
        measured=measured_report(run, context.discipline),
    )
    return report, run


def request_estimate(report: FeedbackReport, model: str) -> tuple[int, int, str]:
    """(images, requests, cost text) for AI coaching of this report."""
    turns = min(MAX_TURNS, len(report.turns))
    if not turns:
        return 0, 0, ""
    images = 3 * turns + min(2, turns)
    # A generous estimate, not a billing cap. Unlisted model prices are never guessed.
    prices = {"gpt-6-astra": (10, 50), "gpt-6-luna": (0.10, 0.50)}
    if model in prices:
        input_price, output_price = prices[model]
        tokens_in = images * IMAGE_TOKENS + TEXT_TOKENS
        estimate = (tokens_in * input_price + MAX_COACH_TOKENS * output_price) / 1_000_000
        cost = f"about USD {estimate:.2f} (estimate, includes maximum output allowance)"
    else:
        cost = "cost depends on the selected model; check its current API pricing"
    return images, 1, cost
