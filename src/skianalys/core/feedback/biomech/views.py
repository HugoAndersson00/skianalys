"""Which way the camera sees the skier, per turn.

Training footage is usually filmed from below or behind with the camera following, so
the view changes as the skier passes. Two 2D cues separate the views:

- Lateral lean only shows from the front or rear: there the inclination swings far to
  each side every turn; from the side it hardly moves.
- Shoulder width relative to torso length: wide from the front/rear, narrow from the
  side. Upper-body rotation also narrows it, so it only confirms the lean cue.

The face is no cue: the pose model reports a nose and eyes from behind as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skianalys.core.pose.processing import RELIABLE_SCORE, Pose
from skianalys.core.pose.skeleton import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER

FRONTAL_LEAN = 25.0  # a turn's peak inclination (degrees) from the front or rear
SIDE_LEAN = 15.0  # below this the turn is seen from the side or the skier hardly leans
FRONTAL_SHOULDERS = 0.55  # shoulder width / torso length, front or rear
SIDE_SHOULDERS = 0.45

FRONTAL, OBLIQUE, SIDE = "frontal", "oblique", "side"


@dataclass(frozen=True)
class TurnView:
    view: str  # FRONTAL (front or rear), OBLIQUE or SIDE
    confident: bool  # both cues agree
    shoulder_ratio: float


def shoulder_ratio(pose: Pose) -> np.ndarray:
    """(T,) shoulder width / torso length, NaN where the trunk isn't reliable."""
    k = pose.keypoints.astype(np.float64)
    ok = (pose.scores[:, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] >= RELIABLE_SCORE).all(axis=1)
    width = np.linalg.norm(k[:, L_SHOULDER] - k[:, R_SHOULDER], axis=1)
    torso = np.linalg.norm(
        (k[:, L_SHOULDER] + k[:, R_SHOULDER]) / 2 - (k[:, L_HIP] + k[:, R_HIP]) / 2, axis=1
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (torso > 1), width / torso, np.nan)


def turn_view(peak_inclination: float, ratios: np.ndarray) -> TurnView:
    """The view of one turn from its peak inclination and its frames' shoulder ratios."""
    finite = ratios[np.isfinite(ratios)]
    ratio = float(np.median(finite)) if len(finite) else float("nan")
    lean = abs(peak_inclination) if np.isfinite(peak_inclination) else 0.0
    if lean >= FRONTAL_LEAN:
        return TurnView(FRONTAL, not ratio < FRONTAL_SHOULDERS, ratio)
    if lean < SIDE_LEAN and ratio < SIDE_SHOULDERS:
        return TurnView(SIDE, True, ratio)
    return TurnView(OBLIQUE, False, ratio)
