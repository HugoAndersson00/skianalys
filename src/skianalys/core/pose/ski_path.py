"""The ski path: the line the skis draw on the snow, compensated for camera motion.

The skis' position is the midpoint of the ankles. Each frame's camera homography (see
core.video.motion) maps it into "snow" coordinates (the first frame's view), which stay
put while the camera pans, tilts or zooms; the inverse homography of the frame on screen
brings the line back into that frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from skianalys.core.pose.processing import RELIABLE_SCORE, Pose, smooth_points
from skianalys.core.pose.skeleton import L_ANKLE, R_ANKLE
from skianalys.core.video.motion import apply_homography, translation

SMOOTH_SECONDS = 0.04  # light smoothing: keeps the line's shape, removes jitter
TRAIL_SECONDS = 2.0  # the trail shows this much of the path behind the skis
FUTURE_OPACITY = 0.35  # whole-run mode: the part still to come is drawn faint
TRAIL_START_OPACITY = 0.1  # the oldest point of the trail; the newest is 1


def as_homographies(camera: np.ndarray) -> np.ndarray:
    """(T, 3, 3) homographies; also accepts plain (T, 2) camera offsets."""
    camera = np.asarray(camera, np.float64)
    if camera.ndim == 2:
        return np.array([translation(dx, dy) for dx, dy in camera])
    return camera


@dataclass
class SkiPath:
    world: np.ndarray  # (T, 2) the skis' position on the snow (first frame's view)
    valid: np.ndarray  # (T,) bool: skis found and camera motion measured
    homographies: np.ndarray  # (T, 3, 3) each frame's pixels -> first frame's
    fps: float
    _inverse: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.valid)

    def on_screen(self, frame: int, span: slice = slice(None)) -> np.ndarray:
        """Where the path's points (``span``) lie in ``frame``, in video pixels."""
        if frame not in self._inverse:
            if len(self._inverse) > 256:
                self._inverse.clear()
            self._inverse[frame] = np.linalg.inv(self.homographies[frame])
        return apply_homography(self._inverse[frame], self.world[span])

    def visible(self, frame: int, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points (N, 2), opacity (N,), valid (N,)) to draw on ``frame``.

        mode "trail": the last TRAIL_SECONDS up to now, fading toward the oldest point.
        mode "whole": the whole run, the part after ``frame`` at FUTURE_OPACITY.
        """
        if not 0 <= frame < len(self):
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool)
        if mode == "trail":
            first = max(0, frame - int(round(TRAIL_SECONDS * self.fps)))
            span = slice(first, frame + 1)
            count = frame + 1 - first
            opacity = np.linspace(TRAIL_START_OPACITY, 1.0, count) if count > 1 else np.ones(1)
        else:
            span = slice(0, len(self))
            opacity = np.where(np.arange(len(self)) <= frame, 1.0, FUTURE_OPACITY)
        points = self.on_screen(frame, span)
        valid = self.valid[span] & ~np.isnan(points).any(axis=1)
        return points, opacity, valid


def ski_path(pose: Pose, camera: np.ndarray, reliable: np.ndarray, fps: float) -> SkiPath:
    """The ski path from the processed pose and the camera motion (homographies or
    offsets, and which frames were measured reliably, from core.video.motion)."""
    homographies = as_homographies(camera)
    ankles = pose.keypoints[:, [L_ANKLE, R_ANKLE]].astype(np.float64)
    found = (pose.scores[:, [L_ANKLE, R_ANKLE]] >= RELIABLE_SCORE).all(axis=1)
    found &= ~np.isnan(ankles).any(axis=(1, 2))
    valid = found & np.asarray(reliable, bool)
    feet = ankles.mean(axis=1)
    world = np.array([apply_homography(h, [p])[0] for h, p in zip(homographies, feet, strict=True)])
    world = smooth_points(world, SMOOTH_SECONDS * fps, weights=valid.astype(float))
    return SkiPath(world, valid & ~np.isnan(world).any(axis=1), homographies, fps)
