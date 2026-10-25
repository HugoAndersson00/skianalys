import numpy as np
import pytest

from skianalys.core.pose import resample


def gradient(h=60, w=80):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 3, y * 4, (x + y) * 1.5], axis=-1).clip(0, 255).astype(np.uint8)


def test_resize_keeps_linear_ramps():
    image = gradient()
    small = resample.resize(image, 40, 30)  # half size: samples between pixel pairs
    assert small.shape == (30, 40, 3)
    assert small[10, 10, 0] == pytest.approx(3 * 20.5, abs=1)
    assert small[10, 10, 1] == pytest.approx(4 * 20.5, abs=1)


def test_crop_is_black_outside_the_image():
    image = np.full((50, 50, 3), 200, np.uint8)
    out = resample.crop(image, center=(0, 25), size_in_image=(40, 40), output=(20, 20))
    assert out.shape == (20, 20, 3)
    assert (out[:, :8] == 0).all() and (out[:, 12:] == 200).all()


@pytest.mark.parametrize("size", [(416, 234), (100, 57), (33, 21)])
def test_resize_matches_opencv(size):
    cv2 = pytest.importorskip("cv2")
    image = np.random.default_rng(0).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    ours = resample.resize(image, *size).astype(int)
    theirs = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR).astype(int)
    assert np.abs(ours - theirs).max() <= 1  # OpenCV rounds its weights to fixed point


def test_crop_matches_opencv_warp():
    cv2 = pytest.importorskip("cv2")
    image = np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    center, size, out = np.array([120.0, 80.0]), np.array([150.0, 200.0]), (192, 256)
    step = size[0] / out[0]
    matrix = np.array([[1 / step, 0, out[0] / 2 - center[0] / step],
                       [0, 1 / step, out[1] / 2 - center[1] / step]])  # fmt: skip
    theirs = cv2.warpAffine(image, matrix, out, flags=cv2.INTER_LINEAR).astype(int)
    ours = resample.crop(image, center, size, out).astype(int)
    assert np.abs(ours - theirs)[2:-2, 2:-2].max() <= 1
