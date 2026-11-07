"""Bilinear image resampling in numpy, matching OpenCV's INTER_LINEAR conventions.

The pose models only need two operations, a resize and an axis-aligned crop, so the app
does without OpenCV (over 100 MB in the packaged app).
"""

from __future__ import annotations

import numpy as np


def _bilinear(image: np.ndarray, xs: np.ndarray, ys: np.ndarray, outside_black: bool) -> np.ndarray:
    """Sample ``image`` (H, W, C) at float positions ``xs`` (W',) and ``ys`` (H',).

    Pixel (i, j) has its centre at (j, i). Outside the image: the nearest edge pixel
    (like cv2.resize), or black (like cv2.warpAffine with a constant border).
    """
    h, w = image.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = (xs - x0).astype(np.float32)[None, :, None]
    fy = (ys - y0).astype(np.float32)[:, None, None]
    out = np.zeros((len(ys), len(xs), image.shape[2]), np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        rows = y0 + dy
        row_ok = (rows >= 0) & (rows < h)
        rows = np.clip(rows, 0, h - 1)
        for dx, wx in ((0, 1 - fx), (1, fx)):
            cols = x0 + dx
            col_ok = (cols >= 0) & (cols < w)
            cols = np.clip(cols, 0, w - 1)
            values = image[rows[:, None], cols[None, :]].astype(np.float32)
            if outside_black:
                values *= (row_ok[:, None] & col_ok[None, :])[..., None]
            out += values * wy * wx
    return out


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Like cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)."""
    h, w = image.shape[:2]
    xs = (np.arange(width) + 0.5) * (w / width) - 0.5
    ys = (np.arange(height) + 0.5) * (h / height) - 0.5
    xs = np.clip(xs, 0, w - 1)  # OpenCV clamps sample positions at the borders
    ys = np.clip(ys, 0, h - 1)
    return np.clip(np.rint(_bilinear(image, xs, ys, outside_black=False)), 0, 255).astype(np.uint8)


def crop(image: np.ndarray, center, size_in_image, output: tuple[int, int]) -> np.ndarray:
    """The box ``center`` ± ``size_in_image`` / 2 scaled onto an image of ``output``
    (width, height), black outside the source. ``size_in_image`` must have the output's
    aspect ratio. Like cv2.warpAffine with the matching scale-and-shift matrix."""
    out_w, out_h = output
    step = float(size_in_image[0]) / out_w  # source pixels per output pixel
    xs = center[0] + (np.arange(out_w) - out_w / 2) * step
    ys = center[1] + (np.arange(out_h) - out_h / 2) * step
    return np.clip(np.rint(_bilinear(image, xs, ys, outside_black=True)), 0, 255).astype(np.uint8)


class Taps:
    """The four neighbours and weights for bilinear samples of an (h, w) image at float
    positions ``xs``, ``ys`` (any equal shape; pixel (i, j) has its centre at (j, i)).
    Work out once, then ``gather`` from several images of that size."""

    def __init__(self, h: int, w: int, xs: np.ndarray, ys: np.ndarray) -> None:
        xs = np.array(xs, np.float32)  # copies: clipped in place below
        ys = np.array(ys, np.float32)
        with np.errstate(invalid="ignore"):
            self.inside = (xs >= -0.5) & (xs <= w - 0.5) & (ys >= -0.5) & (ys <= h - 0.5)
        np.clip(xs, 0, w - 1, out=xs)
        np.clip(ys, 0, h - 1, out=ys)
        xs[~self.inside] = 0  # also NaN, which the clip keeps
        ys[~self.inside] = 0
        # float32 throughout: mixing in integer arrays makes numpy promote to float64.
        x0 = np.minimum(np.floor(xs), np.float32(max(w - 2, 0)))
        y0 = np.minimum(np.floor(ys), np.float32(max(h - 2, 0)))
        fx = xs - x0
        fy = ys - y0
        dx, dy = (1 if w > 1 else 0), (w if h > 1 else 0)
        top = (y0 * np.float32(w) + x0).astype(np.int32)
        gx, gy = np.float32(1) - fx, np.float32(1) - fy
        self.index = (top, top + dx, top + dy, top + dy + dx)
        self.weight = (gx * gy, fx * gy, gx * fy, fx * fy)

    def gather(self, image: np.ndarray) -> np.ndarray:
        """float32 samples of ``image`` (h, w) or (h, w, C)."""
        if image.ndim == 3:
            return np.stack([self.gather(image[..., c]) for c in range(image.shape[2])], -1)
        flat = image.ravel()
        out = np.take(flat, self.index[0]).astype(np.float32, copy=False) * self.weight[0]
        for index, weight in zip(self.index[1:], self.weight[1:], strict=True):
            out += np.take(flat, index) * weight
        return out

    def all_of(self, mask: np.ndarray) -> np.ndarray:
        """Whether all four neighbours are True in the bool ``mask`` (h, w)."""
        flat = mask.ravel()
        out = self.inside.copy()
        for index in self.index:
            out &= flat[index]
        return out


def sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear samples of ``image`` (H, W) or (H, W, C) at float positions ``xs``, ``ys``
    (any equal shape; pixel (i, j) has its centre at (j, i)). Returns float32 values
    (shape of ``xs``, plus C) and where the position lies inside the image (bool)."""
    taps = Taps(image.shape[0], image.shape[1], xs, ys)
    return taps.gather(image), taps.inside


def homography_taps(h: np.ndarray, image_size: tuple[int, int], out_size: tuple[int, int]) -> Taps:
    """Taps for warping an image of ``image_size`` (width, height) through the homography
    ``h`` (its pixels -> output pixels) onto an output of ``out_size``."""
    out_w, out_h = out_size
    inverse = np.linalg.inv(np.asarray(h, np.float64)).astype(np.float32)
    u = np.arange(out_w, dtype=np.float32)[None, :]
    v = np.arange(out_h, dtype=np.float32)[:, None]
    x = inverse[0, 0] * u + inverse[0, 1] * v + inverse[0, 2]
    y = inverse[1, 0] * u + inverse[1, 1] * v + inverse[1, 2]
    z = inverse[2, 0] * u + inverse[2, 1] * v + inverse[2, 2]
    behind = z <= 1e-9  # points that map to infinity or behind the camera
    with np.errstate(divide="ignore", invalid="ignore"):
        x /= z
        y /= z
    if behind.any():
        x[behind] = np.nan
    return Taps(image_size[1], image_size[0], x, y)


def warp_homography(
    image: np.ndarray, h: np.ndarray, out_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """``image`` seen through the homography ``h`` (its pixels -> output pixels), on an
    output of ``out_size`` (width, height). Returns float32 pixels and a bool mask of
    the output pixels the image covers (black elsewhere)."""
    taps = homography_taps(h, (image.shape[1], image.shape[0]), out_size)
    values = taps.gather(image)
    values *= taps.inside[..., None] if values.ndim == 3 else taps.inside
    return values, taps.inside
