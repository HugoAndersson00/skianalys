"""Two runs filmed from the same spot, laid on top of each other: synthetic shots with
known cameras, and gate poles whose bases must line up."""

import numpy as np
import pytest
from test_motion import H, W, landscape, render

from skianalys.core.video.motion import apply_homography, estimate_camera_motion, translation
from skianalys.core.video.registration import (
    Tie,
    align_runs,
    initial_tie,
    load_alignment,
    overlay_path,
    prepare,
    save_alignment,
    synced_pairs,
    tie_from_pins,
)

FRAMES = 60
FPS = 25.0
CENTRE = np.array([W / 2, H / 2])


def camera(x, y, zoom):
    """Frame pixels -> slope: the view's centre at slope (x, y), zoomed in ``zoom``."""
    to_centre = translation(-CENTRE[0], -CENTRE[1])
    return translation(x, y) @ np.diag([1 / zoom, 1 / zoom, 1.0]) @ to_centre


def camera_a(t):
    return camera(1300 + 6.0 * t, 1300 + 1.5 * t + 8 * np.sin(t / 9), 1.0)


def camera_b(t):  # zoomed in 15 % more, panning a little differently
    return camera(1310 + 6.4 * t, 1290 + 1.2 * t, 1.15 * 1.002**t)


def gates(seed=0):
    rng = np.random.default_rng(seed)
    xs = np.arange(700, 2400, 70) + rng.uniform(-20, 20, 25)[: len(np.arange(700, 2400, 70))]
    ys = 1300 + rng.uniform(-200, 200, len(xs))
    return np.stack([xs, ys], axis=1)


def slope_with_gates(seed=7):
    world = landscape(seed, size=3000)
    for x, y in gates():
        world[int(y) - 70 : int(y), int(x) - 2 : int(x) + 2] = 10  # a pole up from its base
    return world


def with_skier(frame, t, start):
    frame = frame.copy()
    x, y = start[0] + 7 * t, start[1] + 1.5 * t
    frame[int(y) - 50 : int(y) + 50, int(x) - 20 : int(x) + 20] = 240
    return frame, (x - 20, y - 50, x + 20, y + 50)


def make_runs():
    world = slope_with_gates()
    frames_a, frames_b, boxes_a, boxes_b = [], [], [], []
    for t in range(FRAMES):
        fa, ba = with_skier(render(world, camera_a(t)), t, (200, 250))
        fb, bb = with_skier(render(world, camera_b(t)), t, (300, 300))
        frames_a.append(fa)
        frames_b.append(fb)
        boxes_a.append(ba)
        boxes_b.append(bb)
    boxes_a, boxes_b = np.array(boxes_a), np.array(boxes_b)
    motion_a = estimate_camera_motion(lambda i: frames_a[i], FRAMES, boxes_a)
    motion_b = estimate_camera_motion(lambda i: frames_b[i], FRAMES, boxes_b)
    # Independent drift on top of what was measured: the overlay must not follow it.
    drift_a = np.array([translation(0.06 * t, 0.03 * t) for t in range(FRAMES)])
    drift_b = np.array([translation(-0.08 * t, 0.05 * t) for t in range(FRAMES)])
    return {
        "frames_a": frames_a,
        "frames_b": frames_b,
        "boxes_a": boxes_a,
        "boxes_b": boxes_b,
        "camera_a": drift_a @ motion_a.homographies,
        "camera_b": drift_b @ motion_b.homographies,
    }


@pytest.fixture(scope="module")
def runs():
    return make_runs()


def gate_errors(alignment, pairs):
    """(frames, gates) px between where the overlay puts each gate base and where it
    really is in A's frame; NaN for gates not in both views."""
    bases = gates()
    errors = np.full((len(pairs), len(bases)), np.nan)
    for row, (a, b) in enumerate(pairs):
        in_b = apply_homography(np.linalg.inv(camera_b(b)), bases)
        truth = apply_homography(np.linalg.inv(camera_a(a)), bases)
        shown = apply_homography(alignment.display(a, b), in_b)
        visible = (
            (in_b[:, 0] > 20) & (in_b[:, 0] < W - 20) & (in_b[:, 1] > 20) & (in_b[:, 1] < H - 20)
        )
        visible &= (truth[:, 0] > 0) & (truth[:, 0] < W) & (truth[:, 1] > 0) & (truth[:, 1] < H)
        errors[row, visible] = np.linalg.norm(shown - truth, axis=1)[visible]
    return errors


def align(runs, frame_b=None, **kwargs):
    pairs = np.stack([np.arange(FRAMES), np.arange(FRAMES)], axis=1)
    frames_a, frames_b = runs["frames_a"], runs["frames_b"]
    alignment = align_runs(
        lambda i: frames_a[i],
        frame_b or (lambda i: frames_b[i]),
        pairs,
        runs["camera_a"],
        runs["camera_b"],
        FPS,
        runs["boxes_a"],
        runs["boxes_b"],
        **kwargs,
    )
    return alignment, pairs


def test_gates_line_up_through_a_pan_with_different_zoom(runs):
    alignment, pairs = align(runs, sync_row=30)
    errors = gate_errors(alignment, pairs)
    assert np.isfinite(errors).sum() > 200  # plenty of gates seen in both runs
    # In px of a 960 px wide frame (measured: median ~0.08, max ~0.35).
    assert np.nanmedian(errors) <= 0.2
    assert np.nanmax(errors) <= 0.75
    # No swimming: a gate's error hardly changes from one frame to the next.
    assert np.nanmax(np.abs(np.diff(errors, axis=0))) <= 0.4
    assert alignment.measured.mean() > 0.9
    assert alignment.accuracy(30) is not None and alignment.accuracy(30) < 1.0


def test_first_tie_finds_the_zoom_difference(runs):
    a = prepare(runs["frames_a"][10], runs["boxes_a"][10])
    b = prepare(runs["frames_b"][10], runs["boxes_b"][10])
    match = initial_tie(a, b)
    assert match is not None
    zoom = np.sqrt(abs(np.linalg.det(match.homography[:2, :2])))
    truth = np.linalg.inv(camera_a(10)) @ camera_b(10)
    assert zoom == pytest.approx(np.sqrt(np.linalg.det(truth[:2, :2])), abs=0.005)
    points = np.array([[100.0, 100.0], [860.0, 440.0], [480.0, 270.0]])
    found = apply_homography(match.homography, points)
    assert np.abs(found - apply_homography(truth, points)).max() < 1.0


def test_pins_hold_where_nothing_can_be_matched(runs):
    # B's frames as plain snow: nothing to match, so only the pins can place B.
    blank = np.full((H, W), 128, np.uint8)
    truth = np.linalg.inv(camera_a(20)) @ camera_b(20)
    points_b = np.array([[150.0, 120.0], [800.0, 140.0], [820.0, 420.0], [160.0, 400.0]])
    points_a = apply_homography(truth, points_b)
    tie = Tie(20, 20, tie_from_pins(points_a, points_b), True, list(points_a), list(points_b))
    alignment, _ = align(runs, frame_b=lambda i: blank, ties=[tie])
    assert not alignment.measured[19] and alignment.measured[20]
    shown = apply_homography(alignment.display(20, 20), points_b)
    assert np.abs(shown - points_a).max() < 0.5
    assert alignment.accuracy(5) is None  # far from the pin: only predicted


def test_pins_from_two_points_are_a_similarity():
    truth = translation(30, -12) @ np.diag([1.2, 1.2, 1.0])
    points_b = np.array([[10.0, 10.0], [300.0, 50.0]])
    h = tie_from_pins(apply_homography(truth, points_b), points_b)
    assert np.allclose(h, truth, atol=1e-6)
    with pytest.raises(ValueError):
        tie_from_pins([[0, 0]], [[1, 1]])


def test_frames_of_something_else_are_rejected_and_filled_in(runs):
    # Three of B's frames show another slope: no match, and the overlay there comes
    # from the neighbouring frames.
    other = render(landscape(11, size=3000), camera_b(0))
    frames_b = runs["frames_b"]
    alignment, pairs = align(runs, frame_b=lambda i: other if 40 <= i < 43 else frames_b[i])
    assert not alignment.measured[40:43].any()
    assert alignment.measured[:40].all() and alignment.measured[43:].all()
    assert np.nanmax(gate_errors(alignment, pairs)[38:46]) <= 1.0


def test_synced_pairs():
    times_a = np.arange(10) / 25
    times_b = np.arange(8) / 50
    pairs = synced_pairs(times_a, times_b, 0.2, 0.0)  # B starts at A's 0.2 s
    assert pairs[0].tolist() == [5, 0]
    assert pairs[1].tolist() == [6, 2]
    assert pairs[-1, 0] == 8  # B ends at 0.14 s, i.e. A's 0.34 s (+ half a frame)


def test_save_and_load(runs, tmp_path):
    alignment, _ = align(runs, sync_row=0)
    alignment.offsets = (1.5, 2.25)
    path = overlay_path(tmp_path / "a.mp4", tmp_path / "b clip.mp4")
    assert path.name == "a.mp4.skianalys.overlay-b clip.mp4.npz"
    save_alignment(path, alignment)
    loaded = load_alignment(path)
    assert np.allclose(loaded.display(12, 12), alignment.display(12, 12))
    assert loaded.offsets == (1.5, 2.25)
    assert loaded.ties[0].a == alignment.ties[0].a
    assert load_alignment(tmp_path / "missing.npz") is None
