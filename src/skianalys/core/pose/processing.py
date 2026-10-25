"""From raw model output to usable motion: consistent left/right, gaps, smoothing,
and the joint angles shown in the graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skianalys.core.pose.skeleton import (
    ARM_PAIRS,
    BODY_CORE,
    HEAD_PAIRS,
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    LEG_PAIRS,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
)
from skianalys.core.pose.track import PoseTrack

RELIABLE_SCORE = 0.4  # joints below this are not trusted for angles
MAX_GAP_SECONDS = 0.12  # shorter dropouts are bridged by interpolation
SMOOTH_SECONDS = 0.03  # Gaussian sigma for smoothing over time


@dataclass
class Pose:
    """Processed poses for a clip: (T, 17, 2) keypoints and (T, 17) confidence.
    Missing joints are NaN (and score 0)."""

    keypoints: np.ndarray
    scores: np.ndarray
    swapped_legs: np.ndarray  # (T,) bool: frames where left/right legs were swapped back
    swapped_arms: np.ndarray

    def __len__(self) -> int:
        return len(self.scores)

    def reliable(self, joints=BODY_CORE) -> np.ndarray:
        """(T,) bool: every joint in ``joints`` is confidently found."""
        return (self.scores[:, list(joints)] >= RELIABLE_SCORE).all(axis=1)


def process(track: PoseTrack, fps: float) -> Pose:
    kps = track.keypoints.astype(np.float64).copy()
    scores = track.scores.astype(np.float64).copy()
    kps[scores <= 0] = np.nan
    legs = fix_left_right(kps, scores, LEG_PAIRS)
    arms = fix_left_right(kps, scores, ARM_PAIRS)
    _swap(kps, scores, legs | arms, HEAD_PAIRS)  # the head turns with the body
    max_gap = max(1, round(MAX_GAP_SECONDS * fps))
    fill_gaps(kps, scores, max_gap)
    kps = smooth(kps, scores, sigma=SMOOTH_SECONDS * fps)
    return Pose(kps.astype(np.float32), scores.astype(np.float32), legs, arms)


def _swap(kps: np.ndarray, scores: np.ndarray, frames: np.ndarray, pairs) -> None:
    for left, right in pairs:
        kps[frames, left], kps[frames, right] = kps[frames, right].copy(), kps[frames, left].copy()
        scores[frames, left], scores[frames, right] = (
            scores[frames, right].copy(),
            scores[frames, left].copy(),
        )


def fix_left_right(kps: np.ndarray, scores: np.ndarray, pairs, max_gap: int = 10) -> np.ndarray:
    """Make left/right labels consistent over time, in place. Returns (T,) bool of the
    frames that were swapped.

    Each frame is compared with the last frame that had the joints: if swapping the
    sides moves the joints less, the frame is swapped. Which side ends up "left" for
    the whole clip follows the model's majority vote.
    """
    left = [a for a, _ in pairs]
    right = [b for _, b in pairs]
    frames = len(kps)
    swapped = np.zeros(frames, bool)
    previous = None  # (left points, right points, frame index)
    for t in range(frames):
        if not (scores[t, left + right] > 0.2).all():
            continue
        lp, rp = kps[t, left], kps[t, right]
        if previous is not None and t - previous[2] <= max_gap:
            pl, pr, _ = previous
            keep = np.linalg.norm(lp - pl, axis=1).sum() + np.linalg.norm(rp - pr, axis=1).sum()
            swap = np.linalg.norm(lp - pr, axis=1).sum() + np.linalg.norm(rp - pl, axis=1).sum()
            if swap < keep:
                swapped[t] = True
                lp, rp = rp, lp
        previous = (lp.copy(), rp.copy(), t)
    # Runs separated by long gaps were decided independently: that's fine, but the
    # overall choice of sides should follow what the model said most of the time.
    valid = (scores[:, left + right] > 0.2).all(axis=1)
    if valid.any() and swapped[valid].mean() > 0.5:
        swapped[valid] = ~swapped[valid]
    _swap(kps, scores, swapped, pairs)
    return swapped


def fill_gaps(kps: np.ndarray, scores: np.ndarray, max_gap: int) -> None:
    """Interpolate joints missing or unsure for at most ``max_gap`` frames, in place.
    Bridged points get the lower of the two neighbouring scores."""
    frames = len(kps)
    for j in range(kps.shape[1]):
        good = (scores[:, j] >= RELIABLE_SCORE) & ~np.isnan(kps[:, j, 0])
        t = 0
        while t < frames:
            if good[t]:
                t += 1
                continue
            start = t
            while t < frames and not good[t]:
                t += 1
            before, after = start - 1, t
            if before >= 0 and after < frames and after - start <= max_gap:
                w = (np.arange(start, after) - before)[:, None] / (after - before)
                kps[start:after, j] = (1 - w) * kps[before, j] + w * kps[after, j]
                scores[start:after, j] = min(scores[before, j], scores[after, j])


def smooth(kps: np.ndarray, scores: np.ndarray, sigma: float) -> np.ndarray:
    """Confidence-weighted Gaussian smoothing over time. Missing points stay missing."""
    if sigma <= 0:
        return kps
    radius = max(1, int(3 * sigma))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    out = kps.copy()
    for j in range(kps.shape[1]):
        weight = np.where(np.isnan(kps[:, j, 0]), 0.0, np.clip(scores[:, j], 0, 1))
        total = np.convolve(weight, kernel, mode="same")
        for c in range(2):
            values = np.nan_to_num(kps[:, j, c]) * weight
            smoothed = np.convolve(values, kernel, mode="same")
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, j, c] = np.where(weight > 0, smoothed / total, np.nan)
    return out


def smooth_points(
    points: np.ndarray, sigma: float, weights: np.ndarray | None = None
) -> np.ndarray:
    """(T, 2) positions smoothed over time by a Gaussian of ``sigma`` frames, weighted per
    frame (0 = ignore that frame). Frames with no weight nearby stay NaN."""
    points = np.asarray(points, np.float64)
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, np.float64)
    weights = np.where(np.isnan(points).any(axis=1), 0.0, weights)
    if sigma <= 0.5:
        return np.where(weights[:, None] > 0, points, np.nan)
    radius = max(1, int(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    # The ends are padded with the first and last points, so a moving point isn't pulled
    # inward there.
    weights = np.pad(weights, radius, mode="edge")
    padded = np.pad(np.nan_to_num(points), ((radius, radius), (0, 0)), mode="edge")
    total = np.convolve(weights, kernel, mode="valid")
    out = np.empty_like(points)
    for c in range(2):
        summed = np.convolve(padded[:, c] * weights, kernel, mode="valid")
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, c] = np.where(total > 1e-9, summed / total, np.nan)
    return out


# --- angles ------------------------------------------------------------------------------


def joint_angle(kps: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    """(T,) angle a-b-c in degrees (180 = straight), NaN where a joint is missing."""
    v1 = kps[:, a] - kps[:, b]
    v2 = kps[:, c] - kps[:, b]
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = (v1 * v2).sum(axis=1)
    return np.degrees(np.abs(np.arctan2(cross, dot)))


def lean(kps: np.ndarray) -> np.ndarray:
    """(T,) body lean in degrees: the line from the ankles' midpoint to the shoulders'
    midpoint against the image vertical. Positive when the shoulders are to the right."""
    feet = (kps[:, L_ANKLE] + kps[:, R_ANKLE]) / 2
    shoulders = (kps[:, L_SHOULDER] + kps[:, R_SHOULDER]) / 2
    d = shoulders - feet
    return np.degrees(np.arctan2(d[:, 0], -d[:, 1]))


@dataclass(frozen=True)
class Series:
    name: str
    values: np.ndarray  # (T,) degrees, NaN where not reliable
    group: str  # graphs with the same group share a plot


def angle_series(pose: Pose) -> list[Series]:
    """The angles shown in the graphs, masked to frames where their joints are reliable."""
    k, s = pose.keypoints, pose.scores

    def masked(values: np.ndarray, joints) -> np.ndarray:
        ok = (s[:, list(joints)] >= RELIABLE_SCORE).all(axis=1)
        return np.where(ok, values, np.nan)

    def series(name: str, a: int, b: int, c: int, group: str) -> Series:
        return Series(name, masked(joint_angle(k, a, b, c), (a, b, c)), group)

    feet_and_shoulders = (L_SHOULDER, R_SHOULDER, L_ANKLE, R_ANKLE)
    return [
        series("Left knee", L_HIP, L_KNEE, L_ANKLE, "knee"),
        series("Right knee", R_HIP, R_KNEE, R_ANKLE, "knee"),
        series("Left hip", L_SHOULDER, L_HIP, L_KNEE, "hip"),
        series("Right hip", R_SHOULDER, R_HIP, R_KNEE, "hip"),
        Series("Body lean", masked(lean(k), feet_and_shoulders), "lean"),
    ]
