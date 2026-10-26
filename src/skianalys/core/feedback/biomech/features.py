"""Per-turn biomechanical measurements from the 2D skeleton.

Every value is an image projection. Each feature lists the views that can show it:
lateral movement (inclination, angulation, leg length, hands) needs a frontal or oblique
view; fore-aft position and knee flexion need a side view (from the front the knees
flex toward the camera, which a 2D angle hardly shows). A value the turn's view can't
show is NaN.
Inside/outside follow the lean, so left/right labels from the pose model don't matter.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from skianalys.core.analysis.metrics import Metrics, line_lean
from skianalys.core.analysis.turns import Turn
from skianalys.core.feedback.biomech.phases import Phases, split
from skianalys.core.feedback.biomech.views import FRONTAL, OBLIQUE, SIDE, TurnView, turn_view
from skianalys.core.pose.processing import RELIABLE_SCORE, Pose, joint_angle
from skianalys.core.pose.skeleton import (
    BODY_CORE,
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
)

LATERAL = (FRONTAL, OBLIQUE)
ANY = (FRONTAL, OBLIQUE, SIDE)
MIN_COVERAGE = 0.5  # share of a turn's frames with a reliable body, or it isn't measured


@dataclass(frozen=True)
class Feature:
    id: str
    name: str
    unit: str
    views: tuple[str, ...]
    definition: str


FEATURES = (
    Feature("duration", "Turn duration", "s", ANY, "Edge change to edge change."),
    Feature(
        "peak_inclination",
        "Peak inclination",
        "deg",
        LATERAL,
        "Robust peak lean of the feet-to-centre-of-mass line toward the turn's inside.",
    ),
    Feature(
        "apex_timing",
        "Apex timing",
        "% of turn",
        LATERAL,
        "When the inclination peaks; lower means the edge angle is built earlier.",
    ),
    Feature(
        "early_inclination",
        "Inclination at one third of the turn",
        "% of peak",
        LATERAL,
        "How much of the peak lean is already reached a third into the turn.",
    ),
    Feature(
        "angulation_apex",
        "Angulation at apex",
        "deg",
        LATERAL,
        "How much more upright the upper body is than the legs, around the apex.",
    ),
    Feature(
        "angulation_completion",
        "Angulation in completion",
        "deg",
        LATERAL,
        "The same, from the apex to the next edge change.",
    ),
    Feature(
        "angulation_retention",
        "Angulation retention",
        "share of inclination",
        LATERAL,
        "Angulation as a share of the inclination late in the turn (while still loaded) "
        "minus around the apex; negative means the upper body banks into completion.",
    ),
    Feature(
        "shoulder_tilt_ratio",
        "Shoulder tilt / inclination",
        "ratio",
        LATERAL,
        "Shoulder-line tilt toward the inside relative to the inclination, around the "
        "apex; near 1 means the shoulders bank with the legs.",
    ),
    Feature(
        "leg_length_ratio",
        "Inside/outside leg length at apex",
        "ratio",
        LATERAL,
        "Projected inside over outside hip-to-ankle distance; long leg/short leg.",
    ),
    Feature(
        "stance_width",
        "Stance width at apex",
        "hip widths",
        LATERAL,
        "Ankle-to-ankle distance over hip width.",
    ),
    Feature(
        "edge_change_rate",
        "Edge change rate",
        "deg/s",
        LATERAL,
        "Fastest change of inclination through the transition into the next turn.",
    ),
    Feature(
        "transition_extension",
        "Leg length change in transition",
        "ratio",
        LATERAL,
        "Projected hip-to-ankle distance in the transition minus at the apex, over the "
        "outside leg at the apex; positive is an extension (up-unweighting), near zero or "
        "negative a flexion/retraction release.",
    ),
    Feature(
        "inside_hand_height",
        "Inside hand height at apex",
        "torso lengths",
        LATERAL,
        "Inside wrist along the trunk axis: 0 at hip level, 1 at shoulder level.",
    ),
    Feature(
        "outside_hand_height",
        "Outside hand height at apex",
        "torso lengths",
        LATERAL,
        "As above, for the outside wrist.",
    ),
    Feature(
        "hand_width",
        "Hand width at apex",
        "shoulder widths",
        LATERAL,
        "Distance between the wrists across the trunk.",
    ),
    Feature(
        "hand_motion",
        "Hand motion",
        "torso lengths/s",
        LATERAL,
        "Median speed of the wrists relative to the shoulders through the turn.",
    ),
    Feature(
        "separation_index",
        "Upper/lower body separation index",
        "ratio",
        LATERAL,
        "Spread of the upper body's lean over the spread of the inclination; low "
        "means a quiet upper body above active legs.",
    ),
    Feature(
        "fore_aft_apex",
        "Fore-aft hip position at apex",
        "leg lengths",
        (SIDE,),
        "Hips ahead (+) of or behind (-) the ankles along the direction of travel.",
    ),
    Feature(
        "fore_aft_completion",
        "Fore-aft hip position in completion",
        "leg lengths",
        (SIDE,),
        "As above, from the apex to the next edge change.",
    ),
    Feature(
        "knee_angle_apex",
        "Knee angle at apex",
        "deg",
        (SIDE,),
        "Included knee angle of both legs (180 is straight).",
    ),
    Feature(
        "knee_angle_transition",
        "Knee angle in transition",
        "deg",
        (SIDE,),
        "The same, around the edge change into the next turn.",
    ),
    Feature(
        "shank_angle",
        "Shank forward angle at apex",
        "deg",
        (SIDE,),
        "Shin forward of vertical along the direction of travel; ankle flexion.",
    ),
)
BY_ID = {f.id: f for f in FEATURES}


@dataclass
class TurnMeasure:
    number: int
    start: int
    end: int
    side: str  # the way the skier leans on screen: "left" or "right"
    view: TurnView
    phases: Phases
    coverage: float
    values: dict[str, float] = field(default_factory=dict)  # NaN: not measurable here


def _median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else float("nan")


def _peak(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, 90)) if len(finite) else float("nan")


class _Body:
    """Per-frame geometry shared by the features."""

    def __init__(self, pose: Pose):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames
            self._build(pose)

    def _build(self, pose: Pose):
        k = pose.keypoints.astype(np.float64)
        ok = pose.scores >= RELIABLE_SCORE
        k = np.where(ok[..., None], k, np.nan)
        self.k = k
        self.hips = (k[:, L_HIP] + k[:, R_HIP]) / 2
        self.shoulders = (k[:, L_SHOULDER] + k[:, R_SHOULDER]) / 2
        axis = self.shoulders - self.hips
        self.torso = np.linalg.norm(axis, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.up = axis / self.torso[:, None]
        self.shoulder_width = np.linalg.norm(k[:, L_SHOULDER] - k[:, R_SHOULDER], axis=1)
        # Projected hip-to-ankle distance, and thigh plus shank (the leg's own length).
        self.leg = {}
        segments = []
        for name, (hip, knee, ankle) in (
            ("left", (L_HIP, L_KNEE, L_ANKLE)),
            ("right", (R_HIP, R_KNEE, R_ANKLE)),
        ):
            self.leg[name] = np.linalg.norm(k[:, hip] - k[:, ankle], axis=1)
            segments.append(
                np.linalg.norm(k[:, hip] - k[:, knee], axis=1)
                + np.linalg.norm(k[:, knee] - k[:, ankle], axis=1)
            )
        self.leg_length = np.nanmean(segments, axis=0)
        self.knees = np.nanmean(
            [joint_angle(k, L_HIP, L_KNEE, L_ANKLE), joint_angle(k, R_HIP, R_KNEE, R_ANKLE)],
            axis=0,
        )
        self.reliable = pose.reliable(BODY_CORE)

    def inside_outside(self, sign: int):
        """(inside, outside) projected leg lengths, inside being the ankle further toward
        the lean."""
        left_inside = (self.k[:, L_ANKLE, 0] - self.k[:, R_ANKLE, 0]) * sign > 0
        left, right = self.leg["left"], self.leg["right"]
        return np.where(left_inside, left, right), np.where(left_inside, right, left)

    def wrists(self, sign: int):
        """(inside, outside) wrist height along the trunk, and the across-trunk distance."""
        across = np.stack([-self.up[:, 1], self.up[:, 0]], axis=1)  # the trunk's normal
        heights, sideways = [], []
        for wrist in (L_WRIST, R_WRIST):
            rel = self.k[:, wrist] - self.hips
            with np.errstate(invalid="ignore", divide="ignore"):
                heights.append((rel * self.up).sum(axis=1) / self.torso)
            sideways.append((rel * across).sum(axis=1))
        left_x, right_x = self.k[:, L_WRIST, 0], self.k[:, R_WRIST, 0]
        left_inside = (left_x - right_x) * sign > 0
        inside = np.where(left_inside, heights[0], heights[1])
        outside = np.where(left_inside, heights[1], heights[0])
        with np.errstate(invalid="ignore", divide="ignore"):
            width = np.abs(sideways[0] - sideways[1]) / self.shoulder_width
        return inside, outside, width

    def hand_speed(self, fps: float) -> np.ndarray:
        speeds = []
        for wrist in (L_WRIST, R_WRIST):
            rel = self.k[:, wrist] - self.shoulders
            with np.errstate(invalid="ignore", divide="ignore"):
                step = np.linalg.norm(np.diff(rel, axis=0, prepend=rel[:1]), axis=1)
                speeds.append(step * fps / self.torso)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(speeds, axis=0)


def measure_turns(
    pose: Pose,
    metrics: Metrics,
    turns: list[Turn],
    times: np.ndarray,
    fps: float,
    reference: np.ndarray,
    travel: np.ndarray | None = None,
    view_override: str | None = None,
) -> list[TurnMeasure]:
    """Measure each turn. ``travel`` is the skis' (T, 2) path on the snow, if known
    (from core.pose.ski_path); it gives the direction of travel for side views.
    ``view_override`` (FRONTAL or SIDE) replaces the per-turn view detection."""
    from skianalys.core.feedback.biomech.views import shoulder_ratio

    body = _Body(pose)
    ratios = shoulder_ratio(pose)
    speed = body.hand_speed(fps)
    legs_lean = line_lean((body.k[:, L_ANKLE] + body.k[:, R_ANKLE]) / 2, body.hips) - reference
    result = []
    for number, turn in enumerate(turns, 1):
        sign = 1 if turn.side == "right" else -1 if turn.side == "left" else 0
        if not sign:
            continue
        lean = metrics.inclination * sign
        phases = split(lean, turn.start, turn.end, fps)
        if phases is None:
            continue
        span = slice(turn.start, turn.end + 1)
        steer = phases.steering
        peak = _peak(lean[span])
        view = turn_view(peak, ratios[span])
        if view_override:
            view = TurnView(view_override, True, view.shoulder_ratio)
        coverage = float(body.reliable[span].mean())
        values = {"duration": float(times[turn.end] - times[turn.start])}
        inside_leg, outside_leg = body.inside_outside(sign)
        outside_apex = _median(outside_leg[steer])
        inside_hand, outside_hand, hand_width = body.wrists(sign)
        third = turn.start + (turn.end - turn.start) // 3
        rate = np.abs(np.gradient(metrics.inclination)) * fps
        with np.errstate(invalid="ignore", divide="ignore"):
            values.update(
                peak_inclination=peak,
                apex_timing=100 * phases.edge_build,
                early_inclination=100
                * _median(lean[max(turn.start, third - 2) : third + 3])
                / peak,
                angulation_apex=_median(metrics.angulation[steer]),
                angulation_completion=_median(metrics.angulation[phases.completion]),
                shoulder_tilt_ratio=_median(metrics.shoulder_tilt[steer]) / peak,
                leg_length_ratio=_median(inside_leg[steer] / outside_leg[steer]),
                stance_width=_median(metrics.stance_width[steer]),
                edge_change_rate=float(np.nanmax(rate[phases.transition]))
                if np.isfinite(rate[phases.transition]).any()
                else float("nan"),
                transition_extension=(
                    _median((inside_leg + outside_leg)[phases.transition] / 2)
                    - _median((inside_leg + outside_leg)[steer] / 2)
                )
                / outside_apex,
                knee_angle_apex=_median(body.knees[steer]),
                knee_angle_transition=_median(body.knees[phases.transition]),
                inside_hand_height=_median(inside_hand[steer]),
                outside_hand_height=_median(outside_hand[steer]),
                hand_width=_median(hand_width[steer]),
                hand_motion=_median(speed[span]),
                separation_index=float(
                    np.nanstd(metrics.upper_lean[span]) / np.nanstd(legs_lean[span])
                )
                if np.isfinite(metrics.upper_lean[span]).sum() > 3
                else float("nan"),
            )
        # Angulation as a share of the inclination, while the turn is still loaded (lean at
        # least half its peak): late in the turn against around the apex.
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(lean >= peak / 2, metrics.angulation / lean, np.nan)
        values["angulation_retention"] = _median(share[phases.completion]) - _median(share[steer])
        values.update(_fore_aft(body, phases, travel))
        # Keep only what this view can show, from a turn whose body is mostly found.
        for key in list(values):
            if key != "duration" and (view.view not in BY_ID[key].views or coverage < MIN_COVERAGE):
                values[key] = float("nan")
        result.append(
            TurnMeasure(number, turn.start, turn.end, turn.side, view, phases, coverage, values)
        )
    return result


def _fore_aft(body: _Body, phases: Phases, travel: np.ndarray | None) -> dict[str, float]:
    nan = {"fore_aft_apex": np.nan, "fore_aft_completion": np.nan, "shank_angle": np.nan}
    if travel is None:
        return nan
    path = travel[phases.start : phases.end + 1, 0]
    path = path[np.isfinite(path)]
    if len(path) < 2 or abs(path[-1] - path[0]) < 1:
        return nan
    direction = float(np.sign(path[-1] - path[0]))  # +1: travelling right on screen
    feet = (body.k[:, L_ANKLE] + body.k[:, R_ANKLE]) / 2
    knees = (body.k[:, L_KNEE] + body.k[:, R_KNEE]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        ahead = (body.hips[:, 0] - feet[:, 0]) * direction / body.leg_length
        shank = line_lean(feet, knees) * direction
    return {
        "fore_aft_apex": _median(ahead[phases.steering]),
        "fore_aft_completion": _median(ahead[phases.completion]),
        "shank_angle": _median(shank[phases.steering]),
    }


@dataclass
class FeatureSummary:
    mean: float
    sd: float
    count: int
    left: float  # mean over turns leaning left on screen
    right: float


def summarise(measures: list[TurnMeasure]) -> dict[str, FeatureSummary]:
    """Each feature over the measured turns, and per screen side for symmetry."""
    out = {}
    for feature in FEATURES:

        def values(side=None, key=feature.id):
            return np.array(
                [m.values.get(key, np.nan) for m in measures if side is None or m.side == side],
                dtype=np.float64,
            )

        every = values()
        finite = every[np.isfinite(every)]
        if not len(finite):
            continue
        out[feature.id] = FeatureSummary(
            mean=float(finite.mean()),
            sd=float(finite.std()),
            count=len(finite),
            left=_mean(values("left")),
            right=_mean(values("right")),
        )
    return out


def _mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else float("nan")
