"""Local evidence, timestamp-based sampling, quality checks and input fingerprints.

Quality thresholds are engineering filters, not validated biomechanical norms.
The raw detection mask is retained separately from the smoothed/interpolated pose.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from skianalys.core.analysis.metrics import compute_metrics, reference_angles
from skianalys.core.analysis.turns import edge_changes
from skianalys.core.clipdata import ClipData
from skianalys.core.feedback.knowledge import catalogue
from skianalys.core.feedback.models import (
    ANALYSIS_VERSION,
    PROMPT_VERSION,
    EvidenceQuality,
    FeedbackContext,
    FeedbackEvidence,
    FeedbackReport,
    Measurement,
)
from skianalys.core.pose.processing import RELIABLE_SCORE, Pose, joint_angle, process
from skianalys.core.pose.skeleton import (
    BODY_CORE,
    L_ANKLE,
    L_HIP,
    L_KNEE,
    LEFT_BONES,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    RIGHT_BONES,
)
from skianalys.core.pose.track import PoseTrack

SAMPLES_PER_SEGMENT = 12
BATCH_SIZE = 4
MAX_OUTPUT_TOKENS = 8000
MAX_SUMMARY_TOKENS = 3000
SUMMARY_INPUT_TOKENS = 4000
MAX_IMAGES_PER_BATCH = BATCH_SIZE * (SAMPLES_PER_SEGMENT + 1)


def validate_track(track: PoseTrack, times: np.ndarray, context: FeedbackContext) -> None:
    if len(track) != len(times) or context.end_frame >= len(times):
        raise ValueError(
            "Tracking does not match the selected video frames. Track the skier again."
        )
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Feedback needs increasing, finite video timestamps.")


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
        "run_discipline": data.run.discipline,
        "markers": [[m.kind, m.frame, m.gate] for m in data.markers if m.kind in ("gate", "edge")],
        "verticals": [[d.frame, d.points] for d in data.drawings if d.kind == "vertical"],
        "versions": [ANALYSIS_VERSION, PROMPT_VERSION, catalogue()["digest"], model],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(times).tobytes())
    if track is not None:
        for array in (track.keypoints, track.scores, track.source, track.boxes):
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def sample_frames(times: np.ndarray, start: int, end: int) -> list[int]:
    """Sample in real time, not frame number; keep the exact boundary frames."""
    targets = np.linspace(times[start], times[end], SAMPLES_PER_SEGMENT)
    right = np.clip(np.searchsorted(times, targets), start, end)
    left = np.maximum(right - 1, start)
    nearest = np.where(abs(times[left] - targets) < abs(times[right] - targets), left, right)
    return sorted({start, end, *map(int, nearest)})


def _longest_gap(mask: np.ndarray, times: np.ndarray) -> float:
    if not len(mask):
        return 0.0
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    # A video-frame dropout also hides movement even when both endpoint poses are good.
    best = max(0.0, float(np.max(np.diff(times))) - step) if len(times) > 1 else 0.0
    begin = None
    for i, good in enumerate([*mask, True]):
        if not good and begin is None:
            begin = i
        elif good and begin is not None:
            best = max(best, float(times[i - 1] - times[begin]) + step)
            begin = None
    return best


def _geometry(pose: Pose) -> np.ndarray:
    points = pose.keypoints[:, BODY_CORE].astype(float)
    finite = np.isfinite(points).all(axis=(1, 2))
    safe = np.where(np.isfinite(points), points, 0)
    height = np.ptp(safe[:, :, 1], axis=1)
    good = finite & (height >= 40)
    for a, b in (*LEFT_BONES[2:], *RIGHT_BONES[2:]):
        length = np.linalg.norm(pose.keypoints[:, a] - pose.keypoints[:, b], axis=1)
        good &= (length > 0.06 * height) & (length < 0.85 * height)
    # Sudden relative-shape changes are suspicious even with high detector scores.
    shape = safe - safe.mean(axis=1, keepdims=True)
    shape /= np.maximum(height[:, None, None], 1)
    jump = np.max(np.linalg.norm(np.diff(shape, axis=0), axis=2), axis=1)
    good[1:] &= jump < 0.45
    return good


def _windows(times: np.ndarray, start: int, end: int):
    while start < end:
        stop = min(end, int(np.searchsorted(times, times[start] + 2.0)))
        stop = max(start + 1, stop)
        yield start, stop, "window"
        if stop == end:
            break
        start = max(start + 1, int(np.searchsorted(times, times[stop] - 0.25)))


def _segments(times, context, edges, boundary):
    start, end = context.start_frame, context.end_frame
    complete = [(a, b) for a, b in zip(edges, edges[1:], strict=False) if start <= a < b <= end]
    cursor = start
    for a, b in complete:
        if a > cursor:
            yield from _windows(times, cursor, a)
        yield a, b, boundary
        cursor = b
    if cursor < end:
        yield from _windows(times, cursor, end)


def prepare_evidence(
    track: PoseTrack,
    data: ClipData,
    times: np.ndarray,
    context: FeedbackContext,
) -> list[FeedbackEvidence]:
    validate_track(track, times, context)
    pose = process(track, 1 / float(np.median(np.diff(times))))
    raw = (
        (track.scores[:, BODY_CORE] >= RELIABLE_SCORE).all(axis=1)
        & np.isfinite(track.keypoints[:, BODY_CORE]).all(axis=(1, 2))
        & (track.source != 0)
    )
    filled = pose.reliable(BODY_CORE) & ~raw
    geometric = _geometry(pose)
    metrics = compute_metrics(pose, reference_angles(data.drawings, len(times)))
    edges = sorted({m.frame for m in data.markers if m.kind == "edge"})
    boundary = "marker"
    if len(edges) < 2:
        edges = []
        boundary = "body_transition"
        if context.view == "front_rear":
            safe_lean = metrics.inclination.copy()
            safe_lean[~(raw & geometric)] = np.nan
            fps = 1 / float(np.median(np.diff(times)))
            proposed = edge_changes(safe_lean, fps)
            # A long dropout cannot establish a transition between either end.
            edges = [
                e
                for e in proposed
                if _longest_gap(raw[max(0, e - 2) : e + 3], times[max(0, e - 2) : e + 3]) <= 0.12
            ]
    calibrated = any(d.kind == "vertical" for d in data.drawings)
    spans = []
    for a, b, origin in _segments(times, context, edges, boundary):
        if origin == "body_transition" and _longest_gap(raw[a : b + 1], times[a : b + 1]) > 0.12:
            spans.extend(_windows(times, a, b))
        else:
            spans.append((a, b, origin))
    result = []
    for number, (a, b, origin) in enumerate(spans, 1):
        span = slice(a, b + 1)
        weights = np.diff(times[a : b + 1], append=times[b])
        weights[-1] = float(np.median(np.diff(times[a : b + 1])))
        coverage = float(np.average(raw[span], weights=weights))
        geometry = float(np.average(geometric[span], weights=weights))
        gap = _longest_gap(raw[span], times[span])
        reasons = []
        if coverage < 0.8:
            reasons.append("Fewer than 80% of the relevant raw body detections are usable.")
        if gap > 0.12:
            reasons.append(
                "A tracking gap exceeds 0.12 s; interpolated poses are not measurements."
            )
        if geometry < 0.9:
            reasons.append("Small, overlapping or unstable body geometry limits interpretation.")
        if context.view == "mixed":
            reasons.append("Mixed or changing view: visual findings remain tentative.")
        if origin == "body_transition":
            reasons.append("Boundaries estimate body transitions, not measured ski edge changes.")
        elif origin == "window":
            reasons.append("Time sequence: complete turn boundaries have not been established.")
        assessment = (
            "Supported" if coverage >= 0.8 and geometry >= 0.9 and gap <= 0.12 else "Tentative"
        )
        if coverage < 0.3 or geometry < 0.3:
            assessment = "Not assessable"
        if context.view == "mixed" and assessment == "Supported":
            assessment = "Tentative"
        measures = [
            Measurement(
                id="duration",
                name="Sequence duration",
                value=float(times[b] - times[a]),
                unit="s",
                definition="Elapsed time from actual video timestamps.",
            )
        ]
        if context.view == "front_rear" and calibrated and assessment != "Not assessable":
            for key, title, values in (
                (
                    "inclination",
                    "Projected inclination (90th percentile)",
                    abs(metrics.inclination),
                ),
                ("angulation", "Projected angulation (90th percentile)", metrics.angulation),
            ):
                eligible = values[span][raw[span] & geometric[span]]
                eligible = eligible[np.isfinite(eligible)]
                if len(eligible):
                    measures.append(
                        Measurement(
                            id=key,
                            name=title,
                            value=round(float(np.percentile(eligible, 90)), 1),
                            unit="deg (2D)",
                            definition="Image projection relative to supplied vertical. "
                            "Body reference approximates hips/trunk, not measured centre of mass.",
                        )
                    )
        if context.view == "front_rear" and not calibrated:
            reasons.append(
                "Add a reliable vertical reference to enable projected lean measurements."
            )
        if context.view == "side" and assessment != "Not assessable":
            for label, joints in (("A", (L_HIP, L_KNEE, L_ANKLE)), ("B", (R_HIP, R_KNEE, R_ANKLE))):
                angles = joint_angle(pose.keypoints, *joints)[span]
                angles = angles[raw[span] & geometric[span] & np.isfinite(angles)]
                if len(angles):
                    for percentile in (10, 90):
                        measures.append(
                            Measurement(
                                id=f"knee_{label}_{percentile}",
                                name=f"Tracked leg {label} knee angle ({percentile}th percentile)",
                                value=round(float(np.percentile(angles, percentile)), 1),
                                unit="deg (2D)",
                                definition="Included image angle: 180 means straight, not flexion. "
                                "A/B labels are not verified anatomical or inside/outside legs.",
                            )
                        )
        lean = metrics.inclination[span]
        valid_lean = lean[np.isfinite(lean)]
        side = "unknown"
        if context.view == "front_rear" and origin != "window" and len(valid_lean):
            median = float(np.median(valid_lean))
            side = "right" if median > 3 else "left" if median < -3 else "unknown"
        result.append(
            FeedbackEvidence(
                id=f"segment-{number}",
                label=f"{'Sequence' if origin == 'window' else 'Turn'} {number}",
                start_frame=a,
                end_frame=b,
                start_time=float(times[a]),
                end_time=float(times[b]),
                boundary=origin,
                screen_side=side,
                sample_frames=sample_frames(times, a, b),
                sample_times={frame: float(times[frame]) for frame in sample_frames(times, a, b)},
                quality=EvidenceQuality(
                    raw_coverage=coverage,
                    interpolated_share=float(filled[span].mean()),
                    geometry_coverage=geometry,
                    max_gap_seconds=gap,
                    assessment=assessment,
                    reasons=reasons,
                ),
                measurements=measures,
                gate_times=[
                    float(times[m.frame])
                    for m in data.markers
                    if m.kind == "gate" and a <= m.frame <= b
                ],
            )
        )
    return result


def make_report(video, track, data, times, context, model) -> FeedbackReport:
    return FeedbackReport(
        context=context,
        fingerprint=fingerprint(video, track, data, times, context, model),
        knowledge_version=catalogue()["version"],
        evidence=prepare_evidence(track, data, times, context),
    )


def cloud_segments(report: FeedbackReport) -> list[FeedbackEvidence]:
    return [
        e
        for e in report.evidence
        if e.quality.assessment != "Not assessable" and len(e.sample_frames) >= 6
    ]


def request_estimate(report: FeedbackReport, model: str) -> tuple[int, int, str]:
    segments = cloud_segments(report)
    images = sum(len(e.sample_frames) + 1 for e in segments)
    batches = (len(segments) + BATCH_SIZE - 1) // BATCH_SIZE
    # 768px max crops and 1280px context, high detail, plus a generous text allowance,
    # and one text-only coach summary after the image batches.
    # An estimate, not a billing cap. Unlisted model prices are never guessed.
    prices = {"gpt-6-astra": (10, 50), "gpt-6-luna": (0.10, 0.50)}
    if model in prices:
        input_price, output_price = prices[model]
        summary = (SUMMARY_INPUT_TOKENS * input_price + MAX_SUMMARY_TOKENS * output_price) * (
            batches > 0
        )
        estimate = (
            images * 1200 * input_price + batches * MAX_OUTPUT_TOKENS * output_price + summary
        ) / 1_000_000
        cost = f"about USD {estimate:.2f} (estimate, includes maximum output allowance)"
    else:
        cost = "cost depends on the selected model; check its current API pricing"
    return images, batches, cost
