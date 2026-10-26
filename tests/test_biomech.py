"""Per-turn biomechanics from synthetic skiers with known geometry."""

import math

import numpy as np
import pytest
from test_analysis import skier

from skianalys.core.clipdata import ClipData
from skianalys.core.feedback.biomech.clip import BiomechRun, measure_clip
from skianalys.core.feedback.biomech.features import BY_ID, FEATURES, summarise
from skianalys.core.feedback.biomech.phases import split
from skianalys.core.feedback.biomech.report import measured_report
from skianalys.core.feedback.biomech.rules import Assessment, Evidence, elements, rank
from skianalys.core.feedback.biomech.views import FRONTAL, OBLIQUE, SIDE, turn_view
from skianalys.core.feedback.knowledge import sources
from skianalys.core.pose.skeleton import L_SHOULDER, L_WRIST, R_SHOULDER, R_WRIST
from skianalys.core.pose.track import DETECTED, PoseTrack

FPS = 50


def frame(lean, inside_hand=0.0, outside_hand=1.0, shoulders=30.0):
    """A skier from behind leaning ``lean`` degrees, upper body at half the lean (so it
    angulates). Wrists sit ``inside_hand``/``outside_hand`` of the way from hips to
    shoulders along the trunk, on the inside and outside of the turn."""
    kps = skier(lean, lean / 2, inside_bend=8)
    mid = (kps[L_SHOULDER] + kps[R_SHOULDER]) / 2
    kps[L_SHOULDER], kps[R_SHOULDER] = mid - (shoulders / 2, 0), mid + (shoulders / 2, 0)
    upper = math.radians(lean / 2)
    hips = mid + 60 * np.array([-math.sin(upper), math.cos(upper)])
    across = np.array([math.cos(upper), math.sin(upper)])  # perpendicular to the trunk
    side = 1 if lean >= 0 else -1
    for wrist, toward, height in (
        (R_WRIST if side > 0 else L_WRIST, side, inside_hand),
        (L_WRIST if side > 0 else R_WRIST, -side, outside_hand),
    ):
        kps[wrist] = hips + height * (mid - hips) + toward * 40 * across
    return kps


def track_of(frames):
    points = np.stack(frames).astype(np.float32)
    n = len(points)
    scores = np.where(np.isfinite(points[:, :, 0]), 0.9, 0).astype(np.float32)
    boxes = np.tile([350, 580, 650, 820], (n, 1)).astype(np.float32)
    return PoseTrack(
        points, scores, boxes, np.full(n, DETECTED, np.uint8), times=np.arange(n) / FPS
    )


def run_of(frames):
    track = track_of(frames)
    return measure_clip(track, ClipData(), track.times, 0, len(frames) - 1)


def turning(amplitude=40.0, seconds=6.0, **kwargs):
    times = np.arange(int(seconds * FPS)) / FPS
    return [frame(amplitude * math.sin(t * math.pi / 0.8), **kwargs) for t in times]


@pytest.mark.parametrize(
    ("lean", "ratio", "view", "confident"),
    [
        (45, 0.9, FRONTAL, True),
        (45, 0.4, FRONTAL, False),
        (8, 0.3, SIDE, True),
        (20, 0.8, OBLIQUE, False),
    ],
)
def test_view_from_lean_swing_and_shoulder_width(lean, ratio, view, confident):
    result = turn_view(lean, np.full(20, ratio))
    assert (result.view, result.confident) == (view, confident)


def test_phases_follow_the_inclination_peak():
    lean = np.r_[np.linspace(0, 40, 30), np.linspace(40, 0, 20)]
    phases = split(lean, 0, 49, FPS)
    assert phases.apex == 29 and phases.edge_build == pytest.approx(29 / 49)
    assert phases.initiation.stop <= phases.steering.start + 1
    assert phases.steering.start <= phases.apex < phases.steering.stop
    assert phases.completion.start >= phases.apex and phases.completion.stop == 50
    assert split(np.full(50, np.nan), 0, 49, FPS) is None


def test_turns_are_measured_with_units_and_views():
    run = run_of(turning())
    assert len(run.turns) >= 5 and run.boundaries == "auto"
    for turn in run.turns:
        assert turn.view.view == FRONTAL
        assert turn.values["duration"] == pytest.approx(0.8, abs=0.05)
        assert turn.values["peak_inclination"] > 25
        assert turn.values["angulation_apex"] > 5  # the upper body is more upright
        assert 30 < turn.values["apex_timing"] < 70
        assert math.isnan(turn.values["fore_aft_apex"])  # no side view, no camera path
        assert math.isnan(turn.values["knee_angle_apex"])
    assert {t.side for t in run.turns} == {"left", "right"}
    assert set(run.summary) <= {f.id for f in FEATURES}


def test_inside_hand_height_follows_the_turn_not_the_pose_labels():
    run = run_of(turning(inside_hand=0.1, outside_hand=0.9))
    for turn in run.turns:
        assert turn.values["inside_hand_height"] == pytest.approx(0.1, abs=0.1)
        assert turn.values["outside_hand_height"] == pytest.approx(0.9, abs=0.1)
    raised = run_of(turning(inside_hand=0.7, outside_hand=0.7))
    assert raised.summary["inside_hand_height"].mean > run.summary["inside_hand_height"].mean


def test_side_view_hides_lateral_measurements():
    run = run_of(turning(amplitude=10.0, shoulders=12.0))
    assert run.turns and all(t.view.view == SIDE for t in run.turns)
    for turn in run.turns:
        assert math.isnan(turn.values["angulation_apex"])
        assert math.isnan(turn.values["inside_hand_height"])
        assert np.isfinite(turn.values["duration"])


def test_unreliable_turns_keep_only_their_duration():
    frames = turning()
    track = track_of(frames)
    track.scores[::2] = 0  # half the frames lost
    run = measure_clip(track, ClipData(), track.times, 0, len(frames) - 1)
    for turn in run.turns:
        if turn.coverage < 0.5:
            assert [k for k, v in turn.values.items() if np.isfinite(v)] == ["duration"]


def test_summary_splits_screen_sides():
    run = run_of(turning())
    summary = summarise(run.turns)["peak_inclination"]
    assert summary.count == len(run.turns)
    assert np.isfinite(summary.left) and np.isfinite(summary.right)


# --- rules and the measured report ------------------------------------------------------


def test_knowledge_base_is_consistent():
    known = elements()
    catalogue = sources()
    for key, element in known.items():
        assert element["fault"]["name"] and element["strength"]["name"] and element["cue"]
        assert set(element["caused_by"]) <= known.keys(), key
        assert set(element["sources"]) <= catalogue.keys(), key
        for rule in element["rules"]:
            assert rule["feature"] in BY_ID, (key, rule)


def test_there_are_always_things_to_work_on_and_strengths():
    report = measured_report(run_of(turning()), "SL")
    assert len(report.work_on) == 3 and len(report.strengths) == 2
    assert not {i.element for i in report.work_on} & {i.element for i in report.strengths}
    assert report.next_run_focus == report.work_on[0].cue


def test_a_dropped_inside_hand_is_a_measured_fault():
    report = measured_report(run_of(turning(inside_hand=0.0, outside_hand=0.9)), "SL")
    hands = next(i for i in report.work_on if i.element == "hands")
    assert not hands.relative and hands.title.startswith("Inside hand drops")
    assert any(e.feature == "inside_hand_height" and e.value < 0.1 for e in hands.evidence)


def test_a_one_sided_fault_names_the_weaker_side():
    times = np.arange(300) / FPS
    frames = []
    for t in times:
        lean = 40 * math.sin(t * math.pi / 0.8)
        frames.append(frame(lean, inside_hand=0.0 if lean > 0 else 0.6, outside_hand=0.6))
    report = measured_report(run_of(frames), "SL")
    first = report.work_on[0]
    assert first.element == "hands" and first.side == "right-leaning turns"
    assert first.title == "Inside hand drops in right-leaning turns"
    assert {e.scope for e in first.evidence} >= {"left-leaning turns", "right-leaning turns"}
    assert "right-leaning turns" in first.observation


def test_a_root_cause_ranks_above_its_symptom():
    def assessed(key, score):
        return Assessment(key, score, 10, [Evidence("duration", 1.0, "all turns", 10)])

    faults, _ = rank(
        {"angulation": assessed("angulation", 0.1), "hands": assessed("hands", 0.3)}, "SL"
    )
    assert [f.element for f in faults[:2]] == ["hands", "angulation"]
    assert faults[0].causes == ["angulation"] and faults[1].caused_by == ["hands"]


def test_relative_items_do_not_claim_a_fault():
    report = measured_report(run_of(turning()), "SL")
    for item in report.work_on:
        if item.relative:
            assert item.observation.startswith("No clear fault")
            assert item.title in {e["title"] for e in elements().values()}


def test_no_turns_explains_what_to_do():
    run = BiomechRun(FPS, [], {}, "auto")
    report = measured_report(run, "GS")
    assert not report.work_on and "No complete turns" in report.summary
