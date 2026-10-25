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
