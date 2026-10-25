"""Pose tracking and processing, with synthetic skiers and fake models."""

import numpy as np
import pytest

from skianalys.core.pose.processing import (
    angle_series,
    fill_gaps,
    fix_left_right,
    joint_angle,
    lean,
    process,
    smooth,
)
from skianalys.core.pose.skeleton import L_ANKLE, L_HIP, L_KNEE, LEG_PAIRS, R_ANKLE, R_KNEE, K
from skianalys.core.pose.track import (
    DETECTED,
    FOLLOWED,
    NONE,
    PoseTrack,
    box_from_keypoints,
    load_track,
    nearest_box,
    pose_path,
    save_track,
    track_clip,
)

# A stick figure: (x, y) offsets from the hip centre, in pixels, image y pointing down.
FIGURE = np.array(
    [
        (0, -60), (-3, -63), (3, -63), (-6, -61), (6, -61),  # head
        (-12, -45), (12, -45), (-16, -25), (16, -25), (-18, -8), (18, -8),  # arms
        (-8, 0), (8, 0), (-10, 25), (10, 25), (-10, 50), (10, 50),  # legs
    ],
    float,
)  # fmt: skip


def figure_at(x, y, legs_apart=0.0):
    kps = FIGURE + (x, y)
    kps[[L_KNEE, L_ANKLE], 0] -= legs_apart
    kps[[R_KNEE, R_ANKLE], 0] += legs_apart
    return kps


def walking(frames=60):
    """A skier moving right with the legs scissoring past each other (like a side view)."""
    kps = np.stack([figure_at(100 + 3 * t, 200, 15 * np.sin(t / 6)) for t in range(frames)]).astype(
        np.float32
    )
    return kps, np.full((frames, K), 0.9, np.float32)


# --- processing --------------------------------------------------------------------------


def test_left_right_swaps_are_undone():
    kps, scores = walking()
    truth = kps.copy()
    rng = np.random.default_rng(1)
    swap = rng.random(len(kps)) < 0.3  # the model mixes up the legs in 30 % of frames
    for left, right in LEG_PAIRS:
        kps[swap, left], kps[swap, right] = truth[swap, right], truth[swap, left]
    flipped = fix_left_right(kps, scores, LEG_PAIRS)
    np.testing.assert_allclose(kps, truth)
    assert (flipped == swap).all()


def test_fill_gaps_bridges_short_dropouts_only():
    kps = np.zeros((20, K, 2))
    kps[:, :, 0] = np.arange(20)[:, None]  # moves 1 px per frame
    scores = np.full((20, K), 0.9)
    scores[5:8, 0] = 0.1  # 3-frame dropout of the nose: bridged
    kps[5:8, 0] = 99
    scores[10:19, 1] = 0.1  # 9 frames: too long
    fill_gaps(kps, scores, max_gap=4)
    assert kps[5:8, 0, 0] == pytest.approx([5, 6, 7])
    assert scores[10:19, 1] == pytest.approx(0.1)


def test_smoothing_keeps_steady_motion_and_gaps():
    kps = np.zeros((30, K, 2))
    kps[:, :, 0] = np.arange(30)[:, None] * 2.0
    kps[12, 3] = np.nan
    scores = np.full((30, K), 0.9)
    scores[12, 3] = 0
    out = smooth(kps, scores, sigma=1.5)
    assert out[5:25, 0, 0] == pytest.approx(kps[5:25, 0, 0])  # a straight line stays put
    assert np.isnan(out[12, 3, 0])


def test_angles():
    kps = figure_at(0, 0)[None].astype(float)
    straight = joint_angle(kps, L_HIP, L_KNEE, L_ANKLE)[0]
    assert straight == pytest.approx(175.4, abs=0.1)  # thigh 2 px off vertical
    bent = kps.copy()
    bent[0, L_ANKLE] = bent[0, L_KNEE] + (25, 0)  # shin horizontal
    assert joint_angle(bent, L_HIP, L_KNEE, L_ANKLE)[0] == pytest.approx(85.4, abs=0.5)
    assert lean(kps)[0] == pytest.approx(0)
    leaning = kps.copy()
    leaning[0, [5, 6], 0] += 50  # shoulders moved right
    assert lean(leaning)[0] > 20


def test_process_and_series_mask_unreliable_frames():
    kps, scores = walking(40)
    scores[10:30, R_KNEE] = 0.1  # right knee lost for a long time
    track = PoseTrack(kps, scores, np.zeros((40, 4)), np.full(40, DETECTED, np.uint8))
    pose = process(track, fps=50)
    series = {s.name: s.values for s in angle_series(pose)}
    assert np.isnan(series["Right knee"][15]) and not np.isnan(series["Left knee"][15])
    assert not np.isnan(series["Body lean"]).any()
    assert pose.reliable()[5] and not pose.reliable()[15]


# --- tracking ----------------------------------------------------------------------------


class FakeScene:
    """Frames are just indices; the skier moves right, a bystander stands still."""

    def __init__(self, frames=80, gone=()):
        self.frames, self.gone = frames, set(gone)
        self.detector_calls = 0

    def skier(self, i):
        return 200 + 4 * i, 300

    def frame(self, i):
        return np.full((720, 1280, 3), i % 256, np.uint8)  # value encodes the index

    def detect(self, image):
        self.detector_calls += 1
        i = int(image[0, 0, 0])
        boxes = [[1000, 250, 1060, 370]]  # bystander
        if i not in self.gone:
            x, y = self.skier(i)
            boxes.append([x - 25, y - 70, x + 25, y + 55])
        boxes = np.array(boxes, np.float32)
        return boxes, np.full(len(boxes), 0.9, np.float32)

    def pose(self, image, box):
        i = int(image[0, 0, 0])
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 + 6
        if i in self.gone:  # nobody there: the model returns low-confidence junk
            return figure_at(cx, cy).astype(np.float32), np.full(K, 0.1, np.float32)
        x, y = self.skier(i)
        return figure_at(x, y).astype(np.float32), np.full(K, 0.8, np.float32)


def test_tracks_forward_and_backward_from_the_click():
    scene = FakeScene()
    seen = []
    track = track_clip(
        scene.frame, scene.frames, scene.detect, scene.pose, start=40, target=(360, 300),
        progress=lambda done, total: seen.append((done, total)),
    )  # fmt: skip
    assert track.coverage == 1.0
    assert track.keypoints[0, L_HIP] == pytest.approx(np.array(scene.skier(0)) + (-8, 0))
    assert track.keypoints[79, L_HIP] == pytest.approx(np.array(scene.skier(79)) + (-8, 0))
    # Detector every 5th frame, skeleton-following in between.
    assert (track.source == FOLLOWED).sum() > (track.source == DETECTED).sum()
    assert scene.detector_calls < 30
    assert seen[-1] == (80, 80)
    assert track.meta["start"] == 40


def test_follows_the_clicked_person_not_the_bystander():
    scene = FakeScene()
    track = track_clip(scene.frame, scene.frames, scene.detect, scene.pose, 40, (360, 300))
    assert (track.keypoints[:, 0, 0] < 900).all()  # never jumped to the bystander at x=1030


def test_lost_then_found_again():
    scene = FakeScene(gone=range(50, 62))  # hidden behind a gate panel for 12 frames
    track = track_clip(scene.frame, scene.frames, scene.detect, scene.pose, 10, (240, 300))
    assert (track.source[50:62] == NONE).all()
    assert (track.source[63:] != NONE).all()
    assert track.keypoints[70, L_HIP, 0] == pytest.approx(scene.skier(70)[0] - 8)


def test_click_on_nobody_is_refused():
    scene = FakeScene()
    with pytest.raises(ValueError, match="No person"):
        track_clip(scene.frame, scene.frames, scene.detect, scene.pose, 40, (640, 700))


def test_helpers():
    boxes = np.array([[0, 0, 100, 100], [40, 40, 60, 60], [500, 500, 600, 600]], np.float32)
    assert nearest_box(boxes, (50, 50)) == 1  # inside two: the smaller one
    assert nearest_box(boxes, (480, 480)) == 2
    assert nearest_box(np.zeros((0, 4)), (1, 1)) is None
    kps = figure_at(100, 100)
    box = box_from_keypoints(kps, np.full(K, 0.9), (720, 1280))
    assert box[0] < kps[:, 0].min() and box[3] > kps[:, 1].max()
    assert box_from_keypoints(kps, np.zeros(K), (720, 1280)) is None


def test_save_and_load(tmp_path):
    kps, scores = walking(10)
    track = PoseTrack(
        kps, scores, np.zeros((10, 4), np.float32), np.ones(10, np.uint8), {"start": 3}
    )
    video = tmp_path / "Björnrike run.mp4"
    save_track(video, track)
    assert pose_path(video).name == "Björnrike run.mp4.skianalys.pose.npz"
    back = load_track(video)
    np.testing.assert_array_equal(back.keypoints, kps)
    assert back.meta["start"] == 3 and back.meta["version"] == 1
    assert load_track(tmp_path / "other.mp4") is None


def test_real_models_if_installed():
    from skianalys.core.pose.models import DETECTOR, POSE, find_model

    if not (find_model(DETECTOR) and find_model(POSE)):
        pytest.skip("pose models not downloaded")
    from skianalys.core.pose.estimator import Detector, PoseModel

    detect, pose = Detector(find_model(DETECTOR)), PoseModel(find_model(POSE))
    boxes, scores = detect(np.full((720, 1280, 3), 200, np.uint8))  # empty snow
    assert len(boxes) == 0
    kps, scores = pose(np.full((720, 1280, 3), 200, np.uint8), np.array([600, 300, 680, 500]))
    assert kps.shape == (17, 2) and scores.shape == (17,)
