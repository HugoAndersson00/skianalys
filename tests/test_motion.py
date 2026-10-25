"""Camera motion from the background, on synthetic panning shots with known answers."""

import numpy as np
import pytest

from skianalys.core.video.motion import CameraMotion, Cancelled, estimate_camera_motion

W, H = 960, 540


def landscape(seed=0, size=2400):
    """A big textured 'slope' the camera pans over (smooth blobs, like tracks and shadows)."""
    rng = np.random.default_rng(seed)
    noise = rng.random((size // 8, size // 8)).astype(np.float32)
    big = np.kron(noise, np.ones((8, 8), np.float32))  # blocky...
    kernel = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):  # ...then blurred into soft shapes
        big = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), axis, big)
    return (big - big.min()) / (big.max() - big.min()) * 200 + 20


def view(world, x, y):
    """The frame a camera sees when its view's top-left is at (x, y), sub-pixel."""
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    patch = world[y0 : y0 + H + 1, x0 : x0 + W + 1]
    top = patch[:-1, :-1] * (1 - fx) + patch[:-1, 1:] * fx
    bottom = patch[1:, :-1] * (1 - fx) + patch[1:, 1:] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.uint8)


def pan(path, world, skier=None):
    frames = [view(world, x, y) for x, y in path]
    boxes = None
    if skier is not None:
        boxes = np.full((len(path), 4), np.nan)
        for i, (sx, sy) in enumerate(skier):  # a dark 'skier' moving on screen
            frames[i] = frames[i].copy()
            frames[i][int(sy) - 60 : int(sy) + 60, int(sx) - 25 : int(sx) + 25] = 5
            boxes[i] = (sx - 25, sy - 60, sx + 25, sy + 60)
    return frames, boxes


def test_recovers_a_known_pan_with_the_right_sign():
    world = landscape()
    path = [(300 + 3.4 * t, 500 + 1.7 * t) for t in range(40)]  # panning right and down
    frames, _ = pan(path, world)
    motion = estimate_camera_motion(lambda i: frames[i], len(frames))
    error = np.abs(motion.offsets - (np.array(path) - path[0]))
    assert np.median(error) < 0.1  # sub-pixel: typically under a tenth of a pixel
    assert error.max() < 0.5
    assert motion.reliable[1:].all()


def test_ignores_the_moving_skier():
    world = landscape(1)
    path = [(400 + 2.0 * t, 600.0) for t in range(40)]
    skier = [(300 + 9 * t, 270 + 2 * t) for t in range(40)]  # moves much faster on screen
    frames, boxes = pan(path, world, skier)
    motion = estimate_camera_motion(lambda i: frames[i], len(frames), boxes)
    assert np.abs(motion.offsets[:, 0] - 2.0 * np.arange(40)).max() < 0.5


def test_long_pan_drifts_only_a_little():
    world = landscape(2, size=3600)
    path = [(200 + 7.3 * t, 300 + 2.1 * t + 30 * np.sin(t / 15)) for t in range(300)]
    frames, _ = pan(path, world)
    motion = estimate_camera_motion(lambda i: frames[i], len(frames))
    error = np.abs(motion.offsets - (np.array(path) - path[0])).max()
    assert error < 3  # px after a 2200 px pan


def test_featureless_frames_are_flagged_not_trusted():
    world = landscape(3)
    frames, _ = pan([(300 + 4 * t, 500) for t in range(20)], world)
    frames[10] = np.full((H, W), 128, np.uint8)  # e.g. a frame of plain white snow
    motion = estimate_camera_motion(lambda i: frames[i], len(frames))
    assert not motion.reliable[10]
    assert motion.offsets[10, 0] == pytest.approx(40, abs=1)  # carried on at the same speed
    assert motion.offsets[15, 0] == pytest.approx(60, abs=0.5)  # and back on track after


def test_cancel_and_progress():
    world = landscape(4)
    frames, _ = pan([(300 + t, 500) for t in range(30)], world)
    seen = []
    estimate_camera_motion(lambda i: frames[i], 30, progress=lambda d, t: seen.append(d))
    assert seen[-1] == 30
    with pytest.raises(Cancelled):
        estimate_camera_motion(lambda i: frames[i], 30, cancelled=lambda: True)
    assert isinstance(CameraMotion(np.zeros((1, 2)), np.ones(1)).reliable, np.ndarray)


def render(world, to_world):
    """Frame whose pixel (u, v) shows world point to_world @ (u, v, 1) (bilinear)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pts = np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    wx, wy, ww = to_world @ pts
    x, y = (wx / ww).reshape(H, W), (wy / ww).reshape(H, W)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    a = world[y0, x0] * (1 - fx) + world[y0, x0 + 1] * fx
    b = world[y0 + 1, x0] * (1 - fx) + world[y0 + 1, x0 + 1] * fx
    return (a * (1 - fy) + b * fy).astype(np.uint8)


def test_zooming_and_panning_camera_is_a_homography():
    from skianalys.core.video.motion import apply_homography

    world = landscape(5, size=2400)
    centre = np.array([W / 2, H / 2])

    def camera(t):  # frame pixels -> world: pans right and zooms in 0.3 % per frame
        zoom = 1.003**t
        scale = np.diag([1 / zoom, 1 / zoom, 1.0])
        to_centre = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, 1]])
        back = np.array(
            [[1, 0, 700 + centre[0] + 4 * t], [0, 1, 800 + centre[1] + 1.5 * t], [0, 0, 1]]
        )
        return back @ scale @ to_centre

    frames = [render(world, camera(t)) for t in range(60)]
    motion = estimate_camera_motion(lambda i: frames[i], len(frames))
    points = np.array(
        [[100.0, 80.0], [860.0, 90.0], [480.0, 270.0], [120.0, 470.0], [850.0, 460.0]]
    )
    for t in (20, 40, 59):
        truth = apply_homography(np.linalg.inv(camera(0)) @ camera(t), points)
        found = apply_homography(motion.homographies[t], points)
        # px at the corners of a view zoomed in 19 % (a shift-only model is off ~100 px)
        assert np.abs(found - truth).max() < 6.0, t


def test_a_false_jump_is_rejected():
    world = landscape(6)
    path = [(300 + 3 * t, 500.0) for t in range(30)]
    frames, _ = pan(path, world)
    frames[15] = view(world, 1300, 900)  # one frame from somewhere else entirely
    motion = estimate_camera_motion(lambda i: frames[i], len(frames))
    assert not motion.reliable[15]  # not trusted...
    assert motion.offsets[20, 0] == pytest.approx(60, abs=1)  # ...and the path stays on course
