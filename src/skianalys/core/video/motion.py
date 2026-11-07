"""How the camera moved between frames, measured from the background.

Most clips are filmed by someone panning (and tilting, maybe zooming) to follow the
skier. Anything drawn "on the snow", like the ski path, needs that motion. A camera that
turns on the spot moves every point of the picture by the same 3x3 *homography*, near
snow and far snow alike, so that is what is measured, per frame, relative to frame 0:

1. a global shift by phase correlation (FFT) between downscaled grayscale frames, with
   the skier masked out;
2. local shifts of ~45 background patches, relative to that global shift;
3. a robust homography fit to those patch movements (patches that disagree, e.g. where
   the skier passes, are dropped). If too few patches agree, the global shift is used.

Frames are matched against a reference ("anchor") frame rather than their predecessor,
so small errors don't pile up frame by frame.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

TARGET_WIDTH = 480  # frames are downscaled to about this width before matching
# Global correlation peak / spread below this: no reliable match. Clean frames score
# ~150; motion blur during a fast pan drops it to ~10-40 with false matches.
MIN_QUALITY = 20.0
PATCH = 64  # patch size in downscaled pixels
PATCH_STEP = 48  # spacing of the patch grid
PATCH_QUALITY = 6.0  # a patch's own correlation must be at least this clear
MIN_PATCHES = 8  # fewer agreeing patches: fall back to the global shift
REANCHOR_FRACTION = 0.15  # match against a new anchor after the view moved this far
# A real camera can't jerk: a match this far (fraction of the frame) from where the
# recent motion predicts is a false match, unless it keeps saying so for RESYNC_AFTER
# frames (then the camera really did move fast, and the match is accepted).
MAX_JUMP_FRACTION = 0.05
RESYNC_AFTER = 5
STEP_SMOOTHING = 0.3  # how fast the predicted camera speed follows trusted matches
STEP_DECAY = 0.8  # per frame without a trusted match, the predicted speed shrinks
MASK_MARGIN = 0.15  # extra border around the skier's box, as a fraction of its size
# A more complex camera model must cut the patches' misfit (full-resolution px, RMS) by
# this factor and leave a misfit above NOISE_PX to be chosen: a plain pan stays a shift,
# so the extra parameters can't add up to drift over many frames.
MODEL_GAIN = 0.7
NOISE_PX = 0.8


class Cancelled(Exception):
    pass


def apply_homography(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map (N, 2) points through a 3x3 homography; NaN where they end up at infinity
    or behind the camera."""
    points = np.asarray(points, np.float64)
    homogeneous = np.c_[points, np.ones(len(points))] @ np.asarray(h).T
    w = homogeneous[:, 2:3]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = homogeneous[:, :2] / w
    out[(w[:, 0] <= 1e-9)] = np.nan
    return out


def translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


@dataclass
class CameraMotion:
    homographies: np.ndarray  # (T, 3, 3) frame t's pixels -> frame 0's pixels
    quality: np.ndarray  # (T,) match quality; 0 where the motion had to be guessed
    frame_size: tuple[int, int] = (0, 0)

    @property
    def reliable(self) -> np.ndarray:
        return self.quality >= MIN_QUALITY

    @property
    def offsets(self) -> np.ndarray:
        """(T, 2) how far the view moved since frame 0, at the centre of the frame."""
        centre = np.array([[self.frame_size[0] / 2, self.frame_size[1] / 2]])
        return np.array([apply_homography(h, centre)[0] - centre[0] for h in self.homographies])


def _downscale(gray: np.ndarray, factor: int) -> np.ndarray:
    h, w = gray.shape[0] // factor * factor, gray.shape[1] // factor * factor
    small = gray[:h, :w].reshape(h // factor, factor, w // factor, factor)
    return small.mean(axis=(1, 3), dtype=np.float32)


def _peak_offset(values: np.ndarray, index: int) -> float:
    """Sub-pixel position of a peak from its two neighbours, wrapping: a Gaussian fit
    (fits a correlation peak better than a parabola), else a parabola."""
    left, centre, right = values[index - 1], values[index], values[(index + 1) % len(values)]
    if left > 0 and centre > 0 and right > 0:
        left, centre, right = np.log(left), np.log(centre), np.log(right)
    denominator = left - 2 * centre + right
    return float(0.5 * (left - right) / denominator) if denominator < 0 else 0.0


def _correlate(reference: np.ndarray, current: np.ndarray, shape) -> tuple[np.ndarray, float]:
    """Phase correlation of two spectra: how far ``current``'s view has moved from
    ``reference``'s, in (downscaled) pixels, and how clear the match is."""
    cross = reference * np.conj(current)
    cross /= np.abs(cross) + 1e-9
    surface = np.fft.irfft2(cross, s=shape)
    row, col = np.unravel_index(int(np.argmax(surface)), surface.shape)
    quality = float(surface[row, col] / (surface.std() + 1e-12))
    h, w = surface.shape
    dy = row + _peak_offset(surface[:, col], row)
    dx = col + _peak_offset(surface[row, :], col)
    dy = dy - h if dy > h / 2 else dy
    dx = dx - w if dx > w / 2 else dx
    # The peak lies at the view's movement (sign pinned by tests/test_motion.py).
    return np.array([dx, dy]), quality


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares homography mapping ``src`` -> ``dst`` ((N, 2), N >= 4), with
    Hartley normalisation. None if degenerate."""

    def normalise(p):
        centre = p.mean(axis=0)
        scale = np.sqrt(2) / max(np.sqrt(((p - centre) ** 2).sum(axis=1)).mean(), 1e-9)
        t = np.array([[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1]])
        return (np.c_[p, np.ones(len(p))] @ t.T)[:, :2], t

    (s, ts), (d, td) = normalise(src), normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, singular, vt = np.linalg.svd(np.array(rows))
    if singular[-2] < 1e-9:
        return None
    h = np.linalg.inv(td) @ vt[-1].reshape(3, 3) @ ts
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else None


def robust_homography(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """fit_homography, refitted twice without the points that disagree most. Returns the
    homography and which points agree with it, or None."""
    keep = np.ones(len(src), bool)
    h = None
    for _ in range(3):
        if keep.sum() < MIN_PATCHES:
            return None
        h = fit_homography(src[keep], dst[keep])
        if h is None:
            return None
        error = np.linalg.norm(apply_homography(h, src) - dst, axis=1)
        limit = max(3 * np.nanmedian(error[keep]), 1.0)
        new_keep = error <= limit
        if (new_keep == keep).all():
            break
        keep = new_keep
    return (h, keep) if keep.sum() >= MIN_PATCHES else None


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares shift + uniform zoom + rotation mapping ``src`` -> ``dst``."""
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - sc, dst - dc
    a = (s * d).sum() / max((s**2).sum(), 1e-12)  # scale * cos
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum() / max((s**2).sum(), 1e-12)  # scale * sin
    m = np.array([[a, -b], [b, a]])
    t = dc - m @ sc
    return np.array([[a, -b, t[0]], [b, a, t[1]], [0, 0, 1.0]])


def simplest_fit(
    src: np.ndarray, dst: np.ndarray, noise_px: float = NOISE_PX, shift_only: bool = True
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The simplest camera model the patch movements support: a shift, shift + zoom
    (+ rotation), or a full homography (e.g. a wide-angle camera tilting). A richer
    model must leave a misfit above ``noise_px`` to be chosen; ``shift_only=False``
    starts from shift + zoom. Returns the model, which points agree with it, and their
    misfit (RMS, in the points' units)."""
    fitted = robust_homography(src, dst)
    if fitted is None:
        return None
    homography, keep = fitted
    s, d = src[keep], dst[keep]
    shift = np.median(d - s, axis=0)
    models = [translation(*shift), fit_similarity(s, d), homography]
    best, best_error = None, None
    for model in models if shift_only else models[1:]:
        error = float(np.sqrt(np.nanmean(np.sum((apply_homography(model, s) - d) ** 2, axis=1))))
        if best is None or (best_error > noise_px and error < MODEL_GAIN * best_error):
            best, best_error = model, error
    return best, keep, best_error


def simplest_model(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """simplest_fit's model only."""
    fitted = simplest_fit(src, dst)
    return None if fitted is None else fitted[0]


def downscale_factor(width: int, target: int = TARGET_WIDTH) -> int:
    return max(1, round(width / target))


def downscale(gray: np.ndarray, factor: int) -> np.ndarray:
    """Block-average ``gray`` by ``factor`` (float32). Downscaled pixel (i, j) covers
    full-resolution pixels around ``j * factor + (factor - 1) / 2`` (see to_full)."""
    return _downscale(gray, factor)


def to_full(small_points: np.ndarray, factor: int) -> np.ndarray:
    """Downscaled pixel coordinates -> full-resolution pixel coordinates."""
    return np.asarray(small_points, np.float64) * factor + (factor - 1) / 2


def scaling(factor: int) -> np.ndarray:
    """3x3: full-resolution pixels -> downscaled pixels (the inverse of to_full)."""
    offset = (factor - 1) / 2
    return np.array(
        [[1 / factor, 0, -offset / factor], [0, 1 / factor, -offset / factor], [0, 0, 1]]
    )


def skier_mask(shape: tuple[int, int], box, factor: int) -> np.ndarray:
    """(h, w) bool for a downscaled frame: False on the skier's ``box`` (full-resolution
    x1, y1, x2, y2) plus a margin, True elsewhere."""
    mask = np.ones(shape, bool)
    if box is not None and not np.isnan(np.asarray(box, float)).any():
        x1, y1, x2, y2 = (float(v) for v in box)
        mx, my = MASK_MARGIN * (x2 - x1), MASK_MARGIN * (y2 - y1)
        r0, r1 = int(max(0, (y1 - my) / factor)), int(np.ceil((y2 + my) / factor))
        c0, c1 = int(max(0, (x1 - mx) / factor)), int(np.ceil((x2 + mx) / factor))
        mask[r0:r1, c0:c1] = False
    return mask


_PATCH_WINDOW = np.outer(np.hanning(PATCH), np.hanning(PATCH)).astype(np.float32)


def patch_centres(shape: tuple[int, int], step: int = PATCH_STEP) -> list[tuple[int, int]]:
    """The grid of patch centres (x, y) for a downscaled frame of ``shape`` (h, w)."""
    h, w = shape
    half = PATCH // 2
    return [
        (x, y) for y in range(half, h - half + 1, step) for x in range(half, w - half + 1, step)
    ]


def patch_spectrum(small: np.ndarray, mask: np.ndarray, x: int, y: int):
    """Spectrum of the patch centred on (x, y), or None where it can't be matched."""
    half = PATCH // 2
    if x - half < 0 or y - half < 0:
        return None
    patch = small[y - half : y + half, x - half : x + half]
    keep = mask[y - half : y + half, x - half : x + half]
    if patch.shape != (PATCH, PATCH) or keep.mean() < 0.8 or patch[keep].std() < 1.0:
        return None  # off the frame, on the skier, or plain snow without texture
    return np.fft.rfft2((patch - patch[keep].mean()) * keep * _PATCH_WINDOW)


def _patches(small: np.ndarray, mask: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """Spectra of the patches centred on (xs, ys), and which of them can be matched (on
    the frame, mostly background, not plain snow without texture). See patch_spectrum."""
    h, w = small.shape
    half = PATCH // 2
    usable = (xs - half >= 0) & (ys - half >= 0) & (xs + half <= w) & (ys + half <= h)
    # Whole windows from strided views: much cheaper than indexing every pixel.
    top = np.clip(ys, half, h - half) - half
    left = np.clip(xs, half, w - half) - half
    windows = np.lib.stride_tricks.sliding_window_view
    patches = windows(small, (PATCH, PATCH))[top, left]
    keep = windows(mask, (PATCH, PATCH))[top, left]
    count = keep.sum(axis=(1, 2))
    usable &= count >= 0.8 * PATCH * PATCH
    safe = np.maximum(count, 1)
    mean = (patches * keep).sum(axis=(1, 2)) / safe
    centred = (patches - mean[:, None, None]) * keep
    std = np.sqrt((centred**2).sum(axis=(1, 2)) / safe)
    usable &= std >= 1.0
    return np.fft.rfft2(centred * _PATCH_WINDOW, axes=(1, 2)), usable


def _peak_offsets(left: np.ndarray, centre: np.ndarray, right: np.ndarray) -> np.ndarray:
    """_peak_offset for many peaks at once."""
    positive = (left > 0) & (centre > 0) & (right > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = [
            np.where(positive, np.log(np.where(positive, v, 1)), v) for v in (left, centre, right)
        ]
        left, centre, right = logs
        denominator = left - 2 * centre + right
        offset = 0.5 * (left - right) / denominator
    return np.where(denominator < 0, offset, 0.0)


def match_patches(
    reference_small: np.ndarray,
    reference_mask: np.ndarray,
    current_small: np.ndarray,
    current_mask: np.ndarray,
    shift=(0.0, 0.0),
    centres: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Background patches of the current (downscaled) frame and where each one lies in
    the reference, searched around the global ``shift``. Returns (src, dst), (N, 2) in
    downscaled pixels; patches without a clear match are left out.

    All patches are correlated at once (one batched FFT): the same as _correlate on each
    pair of patch_spectrum, many times faster."""
    grid = np.array(
        centres if centres is not None else patch_centres(current_small.shape), int
    ).reshape(-1, 2)
    empty = np.zeros((0, 2))
    if not len(grid):
        return empty, empty
    sx, sy = int(round(shift[0])), int(round(shift[1]))
    xs, ys = grid[:, 0], grid[:, 1]
    current, ok = _patches(current_small, current_mask, xs, ys)
    reference, ok_reference = _patches(reference_small, reference_mask, xs + sx, ys + sy)
    ok &= ok_reference
    if not ok.any():
        return empty, empty
    xs, ys, current, reference = xs[ok], ys[ok], current[ok], reference[ok]
    cross = reference * np.conj(current)
    cross /= np.abs(cross) + 1e-9
    surface = np.fft.irfft2(cross, s=(PATCH, PATCH), axes=(1, 2))
    n = len(surface)
    flat = surface.reshape(n, -1)
    peak = np.argmax(flat, axis=1)
    row, col = np.divmod(peak, PATCH)
    index = np.arange(n)
    top = flat[index, peak]
    quality = top / (flat.std(axis=1) + 1e-12)
    dy = row + _peak_offsets(
        surface[index, row - 1, col], top, surface[index, (row + 1) % PATCH, col]
    )
    dx = col + _peak_offsets(
        surface[index, row, col - 1], top, surface[index, row, (col + 1) % PATCH]
    )
    dy = np.where(dy > PATCH / 2, dy - PATCH, dy)
    dx = np.where(dx > PATCH / 2, dx - PATCH, dx)
    good = (quality >= PATCH_QUALITY) & (np.maximum(np.abs(dx), np.abs(dy)) <= PATCH / 4)
    src = np.stack([xs[good], ys[good]], axis=1).astype(float)
    dst = np.stack([xs[good] + sx + dx[good], ys[good] + sy + dy[good]], axis=1)
    return src, dst


@dataclass
class _Frame:
    small: np.ndarray  # downscaled grayscale
    mask: np.ndarray  # False on the skier
    spectrum: np.ndarray  # of the masked, windowed frame (global match)
    to_first: np.ndarray  # 3x3: this frame's pixels -> frame 0's


class MotionEstimator:
    """Feed frames in order with ``add``; returns each frame's homography to frame 0."""

    def __init__(self, frame_size: tuple[int, int]) -> None:
        width, height = frame_size
        self.factor = downscale_factor(width)
        h, w = height // self.factor, width // self.factor
        self.shape = (h, w)
        self.window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        self.centres = patch_centres(self.shape)
        self.limit = REANCHOR_FRACTION * min(w, h)  # downscaled pixels
        self.anchor: _Frame | None = None
        self.previous: _Frame | None = None
        self.step = np.zeros(2)  # the view's recent movement per frame (smoothed, full px)
        self.last = np.eye(3)
        self.centre = np.array([[width / 2, height / 2]])
        self.max_jump = MAX_JUMP_FRACTION * min(width, height)
        self.misses = 0  # frames in a row without a trusted match

    def _full(self, small_points: np.ndarray) -> np.ndarray:
        """Downscaled pixel centres -> full-resolution pixel coordinates."""
        return to_full(small_points, self.factor)

    def _prepare(self, gray: np.ndarray, box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        small = _downscale(gray, self.factor)
        mask = skier_mask(small.shape, box, self.factor)
        masked = (small - small[mask].mean()) * mask if mask.any() else small
        return small, mask, np.fft.rfft2(masked * self.window)

    def _homography(self, anchor: _Frame, small, mask, shift) -> np.ndarray | None:
        """This frame -> anchor, from patch correspondences around the global ``shift``."""
        src, dst = match_patches(anchor.small, anchor.mask, small, mask, shift, self.centres)
        if len(src) < MIN_PATCHES:
            return None
        return simplest_model(self._full(src), self._full(dst))

    def add(self, gray: np.ndarray, box=None) -> tuple[np.ndarray, float]:
        small, mask, spectrum = self._prepare(gray, box)
        if self.anchor is None:
            self.anchor = self.previous = _Frame(small, mask, spectrum, np.eye(3))
            return np.eye(3), float("inf")
        # Where the camera should be if it keeps moving as it has recently.
        predicted = self.last @ translation(*self.step)
        to_first, quality, via_anchor = None, 0.0, False
        # The anchor first (less drift), then the previous frame (closer, so it still
        # matches during a fast, blurred pan). Accept the first clear match that agrees
        # with the camera's recent motion.
        references = [self.anchor] if self.previous is self.anchor else [self.anchor, self.previous]
        for candidate in references:
            shift, quality = _correlate(candidate.spectrum, spectrum, self.shape)
            if quality < MIN_QUALITY:
                continue
            rough = candidate.to_first @ translation(*(shift * self.factor))
            jump = np.linalg.norm(
                apply_homography(rough, self.centre) - apply_homography(predicted, self.centre)
            )
            if jump > self.max_jump and self.misses < RESYNC_AFTER:
                continue  # an implausible jerk: a false match
            to_reference = self._homography(candidate, small, mask, shift)
            if to_reference is None:  # too few patches agree: the global shift only
                to_reference = translation(*(shift * self.factor))
            to_first, via_anchor = candidate.to_first @ to_reference, candidate is self.anchor
            break
        if to_first is None:
            to_first, quality = predicted, 0.0
            self.step *= STEP_DECAY  # unsure: assume the camera slows down, not runs away
            self.misses += 1
        else:
            moved = apply_homography(to_first, self.centre) - apply_homography(
                self.last, self.centre
            )
            self.step = (1 - STEP_SMOOTHING) * self.step + STEP_SMOOTHING * moved[0]
            self.misses = 0
        self.last = to_first
        self.previous = _Frame(small, mask, spectrum, to_first)
        if quality:
            from_anchor = apply_homography(to_first, self.centre) - apply_homography(
                self.anchor.to_first, self.centre
            )
            # A new anchor once the view moved far, or when the anchor no longer matched.
            if not via_anchor or np.abs(from_anchor).max() > self.limit * self.factor:
                self.anchor = self.previous
        return to_first, quality


def estimate_camera_motion(
    frame: Callable[[int], np.ndarray],
    frames: int,
    boxes: np.ndarray | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> CameraMotion:
    """Camera motion for frames 0..frames-1. ``frame(i)`` returns a grayscale image;
    ``boxes`` (T, 4) are the skier's boxes to ignore (NaN where unknown)."""
    homographies = np.tile(np.eye(3), (frames, 1, 1))
    quality = np.zeros(frames, np.float32)
    estimator = None
    size = (0, 0)
    for i in range(frames):
        if cancelled():
            raise Cancelled
        gray = frame(i)
        if estimator is None:
            size = (gray.shape[1], gray.shape[0])
            estimator = MotionEstimator(size)
        box = boxes[i] if boxes is not None and i < len(boxes) else None
        homographies[i], q = estimator.add(gray, box)
        quality[i] = min(q, 1e6)
        if progress and (i % 20 == 0 or i == frames - 1):
            progress(i + 1, frames)
    return CameraMotion(homographies, quality, size)
