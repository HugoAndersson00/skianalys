"""Technique metrics and turns, with synthetic skiers whose angles are known."""

import math

import numpy as np
import pytest

from skianalys.core.analysis.metrics import compute_metrics, line_lean, reference_angles
from skianalys.core.analysis.runs import analyse, analyse_file
from skianalys.core.analysis.turns import averages, edge_changes, find_turns, turn_stats
from skianalys.core.annotations import Drawing
from skianalys.core.clipdata import ClipData
from skianalys.core.markers import Marker
from skianalys.core.pose.processing import Pose
from skianalys.core.pose.skeleton import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    K,
)
from skianalys.core.pose.track import DETECTED, PoseTrack, save_track


def skier(lean_deg: float, upper_deg: float, inside_bend: float = 0.0, swap_labels=False):
    """A skier seen from behind: legs (feet -> hips) leaning ``lean_deg``, upper body
    (hips -> shoulders) leaning ``upper_deg`` (positive = to the right). The inside leg
    (towards the lean) has its knee pushed out sideways by ``inside_bend`` pixels."""
    kps = np.full((K, 2), np.nan)
    feet = np.array([500.0, 800.0])
    hips = feet + 100 * np.array(
        [math.sin(math.radians(lean_deg)), -math.cos(math.radians(lean_deg))]
    )
    shoulders = hips + 60 * np.array(
        [math.sin(math.radians(upper_deg)), -math.cos(math.radians(upper_deg))]
    )
    side = 1 if lean_deg >= 0 else -1
    for (ankle, knee, hip), dx in (((L_ANKLE, L_KNEE, L_HIP), -12), ((R_ANKLE, R_KNEE, R_HIP), 12)):
        kps[ankle] = feet + (dx, 0)
        kps[hip] = hips + (dx * 0.8, 0)
        kps[knee] = (kps[ankle] + kps[hip]) / 2
        if np.sign(dx) == side:  # this leg is the inside leg
            kps[knee] += (side * inside_bend, 0)
    kps[L_SHOULDER], kps[R_SHOULDER] = shoulders + (-15, 0), shoulders + (15, 0)
    kps[0] = shoulders + (0, -15)
    if swap_labels:  # the model mixed up left and right
        for a, b in ((L_ANKLE, R_ANKLE), (L_KNEE, R_KNEE), (L_HIP, R_HIP)):
            kps[[a, b]] = kps[[b, a]]
    return kps


def pose_of(frames: list[np.ndarray]) -> Pose:
    kps = np.stack(frames).astype(np.float32)
    scores = np.where(np.isnan(kps[..., 0]), 0, 0.9).astype(np.float32)
    n = len(frames)
    return Pose(kps, scores, np.zeros(n, bool), np.zeros(n, bool))


def test_line_lean():
    assert line_lean(np.array([0, 10]), np.array([0, 0])) == pytest.approx(0)
    assert line_lean(np.array([0, 10]), np.array([10, 0])) == pytest.approx(45)
    assert line_lean(np.array([0, 10]), np.array([-10, 0])) == pytest.approx(-45)


def test_reference_angles_interpolate_between_references():
    poles = [
        Drawing("vertical", [(100, 500), (110, 100)], frame=10),  # drawn top-down or
        Drawing("vertical", [(200, 100), (200, 500)], frame=30),  # bottom-up: same thing
        Drawing("line", [(0, 0), (50, 50)], frame=20),  # ignored
    ]
    ref = reference_angles(poles, 40)
    first = math.degrees(math.atan2(10, 400))
    assert ref[0] == pytest.approx(first) and ref[10] == pytest.approx(first)
    assert ref[20] == pytest.approx(first / 2)
    assert ref[30] == pytest.approx(0) and ref[39] == pytest.approx(0)
    assert (reference_angles([], 5) == 0).all()


def test_inclination_and_angulation():
    m = compute_metrics(pose_of([skier(40, 20), skier(-30, -30), skier(1, 0)]), np.zeros(3))
    com_lean = m.inclination[0]
    assert 30 < com_lean < 40  # the centre of mass sits above the hips: between the two
    assert m.angulation[0] == pytest.approx(20, abs=0.5)  # legs 40°, upper body 20°
    assert m.inclination[1] == pytest.approx(-30, abs=0.5)
    assert m.angulation[1] == pytest.approx(0, abs=0.5)  # whole body in one line: banking
    assert np.isnan(m.angulation[2])  # standing almost straight: between turns


def test_reference_corrects_a_tilted_camera():
    tilted = compute_metrics(pose_of([skier(30, 10)]), np.array([5.0]))
    straight = compute_metrics(pose_of([skier(30, 10)]), np.zeros(1))
    assert tilted.inclination[0] == pytest.approx(straight.inclination[0] - 5)
    assert tilted.angulation[0] == pytest.approx(straight.angulation[0])  # a difference


def test_inside_knee_needs_no_left_right_labels():
    m = compute_metrics(pose_of([skier(35, 15, inside_bend=25)]), np.zeros(1))
    swapped = compute_metrics(
        pose_of([skier(35, 15, inside_bend=25, swap_labels=True)]), np.zeros(1)
    )
    assert m.inside_knee[0] < m.outside_knee[0] - 20  # the bent knee is the inside one
    assert swapped.inside_knee[0] == pytest.approx(m.inside_knee[0])
    assert swapped.outside_knee[0] == pytest.approx(m.outside_knee[0])


def sine_inclination(turns=6, fps=50, period=1.0, amplitude=40, noise=0.0, seed=0):
    t = np.arange(int(turns * period * fps)) / fps
    values = amplitude * np.sin(np.pi * t / period)
    if noise:
        values += np.random.default_rng(seed).normal(0, noise, len(t))
    return values


def test_edge_changes_at_zero_crossings():
    changes = edge_changes(sine_inclination(noise=2.0), fps=50)
    assert changes == pytest.approx([50, 100, 150, 200, 250], abs=3)


def test_brief_wobble_is_not_a_turn():
    values = sine_inclination(turns=4)
    values[95:105] = -10  # a short dip to the other side inside a turn...
    values[75:95] = 30
    values[105:125] = 30  # ...surrounded by the same side
    changes = edge_changes(values, fps=50)
    assert all(abs(c - 100) > 5 for c in changes)


def test_turns_from_markers_win_over_auto():
    values = sine_inclination(turns=4)
    pose = pose_of([skier(v, v / 2) for v in values])
    metrics = compute_metrics(pose, np.zeros(len(values)))
    auto = find_turns(metrics, fps=50)
    assert [t.side for t in auto] == ["left", "right"] and auto[0].source == "auto"
    marked = find_turns(metrics, fps=50, edge_markers=[60, 110, 160])
    assert [(t.start, t.end, t.source) for t in marked] == [
        (60, 110, "markers"),
        (110, 160, "markers"),
    ]


def test_turn_stats_are_robust_to_single_bad_frames():
    values = sine_inclination(turns=3)
    pose = pose_of([skier(v, v * 0.6) for v in values])
    metrics = compute_metrics(pose, np.zeros(len(values)))
    times = np.arange(len(values)) / 50
    turn = find_turns(metrics, fps=50)[0]
    clean = turn_stats(turn, metrics, times)
    metrics.inclination[turn.start + 10] = -80  # one absurd frame
    metrics.angulation[turn.start + 10] = 70
    noisy = turn_stats(turn, metrics, times)
    assert clean.duration == pytest.approx(1.0, abs=0.05)
    assert noisy.max_angulation == pytest.approx(clean.max_angulation, abs=1.5)
    assert 0.4 < clean.peak_at < 0.6  # a sine peaks mid-turn
    both = averages([clean, noisy])
    assert both["Duration (s)"] == pytest.approx(clean.duration)


def test_analyse_file_with_stored_times(tmp_path):
    values = sine_inclination(turns=4)
    kps = np.stack([skier(v, v / 2) for v in values]).astype(np.float32)
    n = len(values)
    track = PoseTrack(
        kps, np.full((n, K), 0.9, np.float32), np.zeros((n, 4), np.float32),
        np.full(n, DETECTED, np.uint8), {}, np.arange(n) / 50,
    )  # fmt: skip
    video = tmp_path / "run.mp4"  # no video needed: frame times are in the file
    save_track(video, track)
    data = ClipData(markers=[Marker("gate", 50, 1.0, gate=3), Marker("gate", 150, 3.0, gate=5)])
    result = analyse_file(video, data)
    assert len(result.stats) == 2
    assert len(result.stats_between(1.0, 3.0)) == 2
    assert result.stats_between(2.5, 4.0) == []
    assert analyse_file(tmp_path / "untracked.mp4", data) is None
    again = analyse(result.pose, data, result.times)
    assert [s.turn for s in again.stats] == [s.turn for s in result.stats]
