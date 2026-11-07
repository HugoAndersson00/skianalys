"""The ghost skier: run B's skier cut out of B's frame, to lay over run A's video.

Once B's frame is lined up with A's (core.video.registration), the two backgrounds
match, so around B's skier everything that differs from A is the skier (and the spray).
The cut-out is that difference, inside B's tracked box:

- lighting changes between runs are taken out first (the median difference at the box's
  edge, per colour);
- the skeleton is always part of the cut-out (a white suit on white snow hardly
  differs), and where A's own skier is, only the skeleton counts (there A's skier
  differs from B's background, not B's skier);
- small specks are dropped, and the edge is feathered.
"""

from __future__ import annotations

import numpy as np

from skianalys.core.pose.resample import Taps
from skianalys.core.pose.skeleton import LEFT_BONES, RIGHT_BONES, TORSO_BONES

PAD = 0.35  # the cut-out region: the skier's box grown by this much of its size...
PAD_BELOW = 0.6  # ...and more below the feet, for the spray
MIN_DIFFERENCE = 28  # grey levels: smaller differences are noise, not the skier
NOISE_FACTOR = 3.0  # ...or this many times the spread of the difference at the edge
BONE_RADIUS = 0.07  # skeleton shape: bones this thick, as a fraction of the box height
MIN_SCORE = 0.3  # keypoints below this confidence are left out of the shape
SPECKLE = 2  # px radius: blobs thinner than about this are dropped
FEATHER = 3  # px radius of the soft edge
BONES = (*LEFT_BONES, *RIGHT_BONES, *TORSO_BONES)


def _box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r + 1)² square, by cumulative sums (edges: the part inside)."""
    if radius <= 0:
        return image.astype(np.float32)
    out = image.astype(np.float32)
    for axis in (0, 1):
        n = out.shape[axis]
        padded = np.concatenate(
            [np.zeros_like(np.take(out, [0], axis=axis)), np.cumsum(out, axis=axis)], axis=axis
        )
        hi = np.minimum(np.arange(n) + radius + 1, n)
        lo = np.maximum(np.arange(n) - radius, 0)
        total = np.take(padded, hi, axis=axis) - np.take(padded, lo, axis=axis)
        count = (hi - lo).astype(np.float32)
        out = total / (count[:, None] if axis == 0 else count[None, :])
    return out


def skeleton_shape(
    keypoints: np.ndarray, scores: np.ndarray | None, origin, shape, radius: float
) -> np.ndarray:
    """(h, w) bool: thick bones of the skeleton (keypoints in frame pixels; ``origin``
    is the region's top-left in the frame)."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    u += origin[0]
    v += origin[1]
    out = np.zeros(shape, bool)
    keypoints = np.asarray(keypoints, np.float32)
    found = ~np.isnan(keypoints).any(axis=1)
    if scores is not None:
        found &= np.asarray(scores) >= MIN_SCORE
    for i, j in BONES:
        if not (found[i] and found[j]):
            continue
        p, q = keypoints[i], keypoints[j]
        d = q - p
        length = float(d @ d)
        t = ((u - p[0]) * d[0] + (v - p[1]) * d[1]) / max(length, 1e-6)
        t = np.clip(t, 0, 1)
        out |= (u - p[0] - t * d[0]) ** 2 + (v - p[1] - t * d[1]) ** 2 <= radius**2
    return out


def cutout_region(box, frame_size) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the frame to cut the skier from, or None without a box."""
    box = np.asarray(box, float) if box is not None else None
    if box is None or np.isnan(box).any():
        return None
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    w, h = frame_size
    region = (
        int(max(np.floor(x1 - PAD * bw), 0)),
        int(max(np.floor(y1 - PAD * bh), 0)),
        int(min(np.ceil(x2 + PAD * bw), w)),
        int(min(np.ceil(y2 + PAD_BELOW * bh), h)),
    )
    return region if region[2] - region[0] >= 4 and region[3] - region[1] >= 4 else None


def ghost_cutout(
    frame_b: np.ndarray,
    frame_a: np.ndarray,
    to_a: np.ndarray,
    box_b,
    keypoints_b: np.ndarray | None = None,
    scores_b: np.ndarray | None = None,
    box_a=None,
) -> tuple[np.ndarray, int, int] | None:
    """B's skier as a premultiplied BGRA image (the cut-out region of ``frame_b``) and
    its top-left (x, y) in B's frame; None without a box.

    ``frame_b`` / ``frame_a`` are BGRA (or BGR) frames, ``to_a`` maps B's pixels to A's,
    ``box_b`` is B's skier (x1, y1, x2, y2) and ``keypoints_b`` / ``scores_b`` its
    skeleton; ``box_a`` is A's skier, in A's pixels."""
    hb, wb = frame_b.shape[:2]
    region = cutout_region(box_b, (wb, hb))
    if region is None:
        return None
    x0, y0, x1, y1 = region
    h, w = y1 - y0, x1 - x0
    b = frame_b[y0:y1, x0:x1, :3].astype(np.float32)

    # A, seen through the alignment, at each pixel of the region.
    v, u = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    m = np.asarray(to_a, np.float64)
    z = m[2, 0] * u + m[2, 1] * v + m[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xa = (m[0, 0] * u + m[0, 1] * v + m[0, 2]) / z
        ya = (m[1, 0] * u + m[1, 1] * v + m[1, 2]) / z
    taps = Taps(frame_a.shape[0], frame_a.shape[1], xa, ya)
    a = taps.gather(frame_a[..., :3])
    known = taps.inside & (z > 1e-9)
    if box_a is not None and not np.isnan(np.asarray(box_a, float)).any():
        ax1, ay1, ax2, ay2 = np.asarray(box_a, float)
        known &= ~((xa >= ax1) & (xa <= ax2) & (ya >= ay1) & (ya <= ay2))

    box_height = float(box_b[3] - box_b[1])
    shape = np.zeros((h, w), bool)
    if keypoints_b is not None:
        shape = skeleton_shape(
            keypoints_b, scores_b, (x0, y0), (h, w), max(BONE_RADIUS * box_height, 2.0)
        )

    difference = np.zeros((h, w), np.float32)
    edge = np.zeros((h, w), bool)
    ring = max(int(0.05 * min(h, w)), 2)
    edge[:ring], edge[-ring:], edge[:, :ring], edge[:, -ring:] = True, True, True, True
    edge &= known
    if edge.sum() >= 20:
        light = np.median((b - a)[edge], axis=0)  # the runs' lighting difference
        difference = np.abs(b - a - light).max(axis=2)
        spread = 1.4826 * np.median(np.abs(difference[edge] - np.median(difference[edge])))
        limit = max(MIN_DIFFERENCE, np.median(difference[edge]) + NOISE_FACTOR * spread)
        mask = (difference > limit) & known
        # Specks (snow texture, compression noise) go; the skier's blob stays.
        mask = _box_blur(mask, SPECKLE) > 0.5
    else:  # A doesn't show this place: the skeleton is all there is to go by
        mask = np.zeros((h, w), bool)
    mask |= shape
    if not mask.any():
        mask = shape
    alpha = _box_blur(_box_blur(mask, FEATHER), FEATHER)
    out = np.empty((h, w, 4), np.uint8)
    out[..., :3] = np.clip(b * alpha[..., None] + 0.5, 0, 255)  # premultiplied
    out[..., 3] = np.clip(alpha * 255 + 0.5, 0, 255)
    return out, x0, y0
