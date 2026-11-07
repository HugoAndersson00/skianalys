"""The ghost skier: B's skier cut out against A's lined-up background."""

import numpy as np
from test_motion import landscape

from skianalys.core.video.ghost import cutout_region, ghost_cutout, skeleton_shape
from skianalys.core.video.motion import translation


def to_bgra(gray):
    return np.dstack([np.clip(gray, 0, 255)] * 3 + [np.full(gray.shape, 255)]).astype(np.uint8)


def frames(shift=(0, 0), light=0):
    """A and B: one slope, B's view shifted by ``shift`` and lit ``light`` brighter, with
    a dark skier in B at (400, 250)."""
    world = landscape(8, size=1200).astype(np.float32)
    a = world[100:640, 100:1060]
    sx, sy = shift
    b = world[100 + sy : 640 + sy, 100 + sx : 1060 + sx] + light
    b = b.copy()
    b[200:300, 380:420] = 15  # B's skier
    return to_bgra(a), to_bgra(b), translation(*shift), (380.0, 200.0, 420.0, 300.0)


def test_cuts_out_the_skier_and_not_the_snow():
    a, b, to_a, box = frames(shift=(12, -7), light=20)  # other view, other light
    image, x0, y0 = ghost_cutout(b, a, to_a, box)
    alpha = image[..., 3].astype(float) / 255
    skier = alpha[200 - y0 + 10 : 300 - y0 - 10, 380 - x0 + 5 : 420 - x0 - 5]
    assert skier.min() > 0.95
    snow = alpha.copy()
    snow[200 - y0 - 8 : 300 - y0 + 8, 380 - x0 - 8 : 420 - x0 + 8] = 0
    assert snow.max() < 0.05  # the lit-up background doesn't come along
    # Premultiplied: colour never above alpha.
    assert (image[..., :3].max(axis=2) <= image[..., 3]).all()


def test_where_a_skier_is_only_the_skeleton_counts():
    a, b, to_a, box = frames()
    a = a.copy()
    a[150:350, 300:500, :3] = 0  # A's skier right there
    keypoints = np.full((17, 2), np.nan)
    keypoints[5], keypoints[11] = (400, 210), (400, 290)  # a shoulder and a hip
    scores = np.ones(17)
    image, x0, y0 = ghost_cutout(b, a, to_a, box, keypoints, scores, box_a=(300, 150, 500, 350))
    alpha = image[..., 3]
    assert alpha[250 - y0, 400 - x0] > 240  # on the bone shoulder-hip
    assert alpha[250 - y0, 385 - x0] < 30  # B's skier but off the skeleton: not known here


def test_no_box_no_ghost():
    a, b, to_a, _ = frames()
    assert ghost_cutout(b, a, to_a, (np.nan,) * 4) is None
    assert ghost_cutout(b, a, to_a, None) is None
    assert cutout_region((10, 10, 30, 60), (960, 540)) == (3, 0, 37, 90)
    assert cutout_region((10, 10, 12, 11), (960, 540)) is None  # too small to show
    assert cutout_region((950, 530, 960, 540), (960, 540))[2:] == (960, 540)  # clipped


def test_skeleton_shape():
    keypoints = np.full((17, 2), np.nan)
    keypoints[5], keypoints[11] = (20, 10), (20, 50)
    shape = skeleton_shape(keypoints, None, (0, 0), (60, 40), 3)
    assert shape[30, 20] and shape[30, 22] and not shape[30, 25]
    assert not shape[55, 20]  # past the hip
