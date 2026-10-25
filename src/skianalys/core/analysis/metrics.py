"""Ski technique metrics per frame, from the processed pose.

All lean-type angles are measured against true vertical: the image vertical corrected by
the clip's vertical references (lines drawn along gate poles, see ``reference_angles``).
Angles are 2D, in the image: comparable between runs filmed from the same spot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skianalys.core.annotations import Drawing
from skianalys.core.pose.processing import RELIABLE_SCORE, Pose, joint_angle
from skianalys.core.pose.skeleton import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
)

# Below this |inclination| the skier is between turns: inside/outside is undefined.
NEUTRAL_DEGREES = 3.0
# The body's centre of mass, approximated a quarter of the way from the hips to the
# shoulders (in a skiing stance it sits just above the hip joints).
COM_ABOVE_HIPS = 0.25


def line_lean(bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Angle of the line bottom -> top against the image vertical, in degrees.
    0 = straight up, positive = leaning to the right. Works on (..., 2) arrays."""
    d = top - bottom
    return np.degrees(np.arctan2(d[..., 0], -d[..., 1]))


def reference_angles(drawings: list[Drawing], frames: int) -> np.ndarray:
    """(frames,) image angle of true vertical, from the clip's vertical references.

    Each reference holds from its own frame; between two references the angle changes
    linearly (a slowly tilting camera); before the first and after the last it stays
    constant. With no references: 0 (the image vertical is taken as true vertical).
    """
    refs = sorted(
        (d.frame, _vertical_angle(d))
        for d in drawings
        if d.kind == "vertical" and len(d.points) == 2
    )
    if not refs:
        return np.zeros(frames)
    xs, angles = zip(*refs, strict=True)
    return np.interp(np.arange(frames), xs, angles)


def _vertical_angle(drawing: Drawing) -> float:
    """Image angle of a drawn reference line, taking its upper end as 'up'."""
    (x1, y1), (x2, y2) = drawing.points
    if y1 < y2:  # point 1 is higher on screen
        (x1, y1), (x2, y2) = (x2, y2), (x1, y1)
    return float(line_lean(np.array([x1, y1]), np.array([x2, y2])))


@dataclass
class Metrics:
    """Per-frame metrics, NaN where the joints they need aren't reliable."""

    inclination: np.ndarray  # feet -> centre of mass against vertical; + = leaning right
    upper_lean: np.ndarray  # hips -> shoulders against vertical; + = right
    angulation: np.ndarray  # how much more upright the upper body is than the legs
    inside_knee: np.ndarray  # knee angle (180 = straight) of the leg on the lean side
    outside_knee: np.ndarray
    shoulder_tilt: np.ndarray  # shoulder line against true horizontal; + = lower inside
    stance_width: np.ndarray  # ankle-to-ankle distance in hip widths

    def series(self) -> dict[str, np.ndarray]:
        return {
            "Inclination": self.inclination,
            "Angulation": self.angulation,
            "Upper body": self.upper_lean,
            "Inside knee": self.inside_knee,
            "Outside knee": self.outside_knee,
            "Shoulder tilt": self.shoulder_tilt,
            "Stance width": self.stance_width,
        }


def compute_metrics(pose: Pose, reference: np.ndarray) -> Metrics:
    k = pose.keypoints.astype(np.float64)
    ok = pose.scores >= RELIABLE_SCORE

    def reliable(*joints) -> np.ndarray:
        return ok[:, list(joints)].all(axis=1)

    feet = (k[:, L_ANKLE] + k[:, R_ANKLE]) / 2
    hips = (k[:, L_HIP] + k[:, R_HIP]) / 2
    shoulders = (k[:, L_SHOULDER] + k[:, R_SHOULDER]) / 2
    lower_ok = reliable(L_ANKLE, R_ANKLE, L_HIP, R_HIP)
    upper_ok = reliable(L_HIP, R_HIP, L_SHOULDER, R_SHOULDER)

    com = hips + COM_ABOVE_HIPS * (shoulders - hips)
    inclination = np.where(lower_ok & upper_ok, line_lean(feet, com) - reference, np.nan)
    upper = np.where(upper_ok, line_lean(hips, shoulders) - reference, np.nan)
    side = np.sign(inclination)
    side[np.abs(inclination) < NEUTRAL_DEGREES] = np.nan  # between turns
    legs = np.where(lower_ok, line_lean(feet, hips) - reference, np.nan)
    angulation = (legs - upper) * side  # legs more inclined than the upper body: angulated

    # Inside leg = the one further towards the lean, in the image. That needs no
    # left/right labels, which the model can't get right in side views.
    left_knee = np.where(
        reliable(L_HIP, L_KNEE, L_ANKLE), joint_angle(k, L_HIP, L_KNEE, L_ANKLE), np.nan
    )
    right_knee = np.where(
        reliable(R_HIP, R_KNEE, R_ANKLE), joint_angle(k, R_HIP, R_KNEE, R_ANKLE), np.nan
    )
    left_is_inside = (k[:, L_ANKLE, 0] - k[:, R_ANKLE, 0]) * side > 0
    inside = np.where(np.isnan(side), np.nan, np.where(left_is_inside, left_knee, right_knee))
    outside = np.where(np.isnan(side), np.nan, np.where(left_is_inside, right_knee, left_knee))

    # Shoulder line against horizontal, + when the shoulder on the turn's inside is lower.
    sl, sr = k[:, L_SHOULDER], k[:, R_SHOULDER]
    left_first = np.where((sl[:, 0] < sr[:, 0])[:, None], sl, sr)  # leftmost in the image
    right_second = np.where((sl[:, 0] < sr[:, 0])[:, None], sr, sl)
    d = right_second - left_first
    tilt = np.degrees(np.arctan2(d[:, 1], d[:, 0])) - reference  # + = right side lower
    shoulder_tilt = np.where(reliable(L_SHOULDER, R_SHOULDER), tilt * side, np.nan)

    hip_width = np.linalg.norm(k[:, L_HIP] - k[:, R_HIP], axis=1)
    ankle_gap = np.linalg.norm(k[:, L_ANKLE] - k[:, R_ANKLE], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        stance = np.where(
            reliable(L_HIP, R_HIP, L_ANKLE, R_ANKLE) & (hip_width > 1),
            ankle_gap / hip_width,
            np.nan,
        )

    return Metrics(inclination, upper, angulation, inside, outside, shoulder_tilt, stance)


def graph_series(pose: Pose, metrics: Metrics) -> list:
    """What the Angles panel plots, grouped per plot: lean, knees (inside/outside) and
    hips (left/right)."""
    from skianalys.core.pose.processing import Series, angle_series

    return [
        Series("Inclination", metrics.inclination, "lean"),
        Series("Angulation", metrics.angulation, "lean"),
        Series("Upper body", metrics.upper_lean, "lean"),
        Series("Outside knee", metrics.outside_knee, "knee"),
        Series("Inside knee", metrics.inside_knee, "knee"),
        *(s for s in angle_series(pose) if s.group == "hip"),
    ]
