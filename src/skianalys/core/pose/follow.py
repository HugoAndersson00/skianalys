"""A camera path that follows the tracked skier: where to centre a zoomed-in view."""

from __future__ import annotations

import numpy as np

from skianalys.core.pose.processing import RELIABLE_SCORE, Pose
from skianalys.core.pose.skeleton import BODY_CORE, NOSE

SMOOTH_SECONDS = 0.12  # Gaussian sigma: the camera glides instead of shaking
FRAME_HEIGHTS = 2.2  # an exported follow shot is this many body heights tall


def follow_path(
    pose: Pose, fps: float, smooth_seconds: float = SMOOTH_SECONDS
) -> np.ndarray | None:
    """(T, 2) centre of the skier's body for every frame, in video pixels; None if the
    skier was never found. Gaps are bridged linearly (held at the ends) and the path is
    smoothed over time."""
    core = list(BODY_CORE)
    kps = pose.keypoints[:, core].astype(np.float64)
    ok = (pose.scores[:, core] >= RELIABLE_SCORE) & ~np.isnan(kps[..., 0])
    counts = ok.sum(axis=1)
    found = counts >= 3
    if not found.any():
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = (np.where(ok[..., None], kps, 0).sum(axis=1) / counts[:, None]).astype(np.float64)
    frames = np.arange(len(kps))
    for c in range(2):  # bridge frames without the skier
        centre[:, c] = np.interp(frames, frames[found], centre[found, c])
    sigma = smooth_seconds * fps
    if sigma > 0.5:
        radius = int(3 * sigma)
        kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        kernel /= kernel.sum()
        padded = np.pad(centre, ((radius, radius), (0, 0)), mode="edge")
        centre = np.stack(
            [np.convolve(padded[:, c], kernel, mode="valid") for c in range(2)], axis=1
        )
    return centre


def typical_height(pose: Pose) -> float | None:
    """The skier's usual height in video pixels (head to feet, median over the clip)."""
    joints = [NOSE, *BODY_CORE]
    ys = pose.keypoints[:, joints, 1].astype(np.float64)
    ok = (pose.scores[:, joints] >= RELIABLE_SCORE) & ~np.isnan(ys)
    heights = [
        float(np.max(y[good]) - np.min(y[good]))
        for y, good in zip(ys, ok, strict=True)
        if good.sum() >= 4
    ]
    return float(np.median(heights)) if heights else None


def follow_rect(
    centre: np.ndarray, crop_height: float, frame_size: tuple[int, int]
) -> tuple[float, float, float, float]:
    """(x, y, width, height) of a crop with the frame's aspect ratio, ``crop_height``
    tall, centred on ``centre`` but kept inside the frame."""
    width, height = frame_size
    h = min(max(crop_height, 16.0), height)
    w = h * width / height
    x = min(max(centre[0] - w / 2, 0.0), width - w)
    y = min(max(centre[1] - h / 2, 0.0), height - h)
    return x, y, w, h
