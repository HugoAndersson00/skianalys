"""Lining up two runs filmed from the same spot, so the gates fall on top of each other.

Both runs are filmed by someone standing in one place, panning and zooming to follow the
skier. A camera that only turns and zooms maps every frame onto every other frame by a
3x3 homography, so B's frame b can be laid exactly over A's frame a:

    M(a, b) = inv(H_A[a]) @ W @ H_B[b]

``H_A`` / ``H_B`` are each run's camera motion (frame t -> its frame 0, see
core.video.motion) and ``W`` maps B's frame 0 onto A's frame 0: the "course map". It is
the same for every frame, apart from the motion tracks' slow drift. The motion only
*predicts* the alignment, though: every frame pair is matched directly, background
against background with both skiers masked out, and that measurement is what counts.

1. A *tie* to start from: at the sync point both skiers are at the same gate, so both
   cameras point at the same place. A search over zoom ratios plus phase correlation
   finds it. Or the coach *pins* matching points (gate bases) in both runs.
2. Every synced frame pair is matched against A, starting from the prediction.
3. Measurements that disagree with their neighbours are dropped as false matches, and
   frames without one are filled in from their neighbours. Kept measurements are not
   averaged: each is matched straight against A's frame, so it is steadier than
   anything built from the camera motion, whose small frame-to-frame jitter would make
   the gates shimmer.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from skianalys.core.pose.resample import homography_taps
from skianalys.core.video.motion import (
    MIN_QUALITY,
    Cancelled,
    _correlate,
    apply_homography,
    downscale,
    downscale_factor,
    fit_homography,
    fit_similarity,
    match_patches,
    patch_centres,
    scaling,
    simplest_fit,
    skier_mask,
    to_full,
    translation,
)

FORMAT_VERSION = 1
OVERLAY_SUFFIX = ".skianalys.overlay-{}.npz"  # after A's file name; {} is B's file name
# Frames are downscaled to about this width before matching (as for camera motion):
# wider patches find more texture in spray and blur than at 640 px, and it's faster.
REGISTER_WIDTH = 480
ZOOMS = 1.04 ** np.arange(-9, 9)  # B -> A zoom ratios tried for the first tie (0.70-1.37)
TIE_CANDIDATES = 4  # the zoom ratios with the clearest correlation get a full match
MIN_OVERLAP = 0.25  # of A's frame that B's frame must cover to be matched at all
MIN_MATCHES = 10  # agreeing background patches for a trusted frame
MAX_MISFIT_PX = 3.0  # patches disagreeing more than this (RMS, full px): not trusted
# A match this well supported is right even when the camera motion says otherwise (the
# motion fails in spray, glare and fast pans; a false match never has this many patches).
STRONG_PATCHES = 2 * MIN_MATCHES
STRONG_MISFIT_PX = 1.5
PATCH_STEP = 32  # a denser patch grid than for camera motion: more agreeing patches
ITERATIONS = 3  # warp-and-match rounds per frame, at most
# A round that moves the frame's corners less than this is final: a correction this small
# is measured as well in one round, and more rounds only add noise (and time).
CONVERGED_PX = 1.0
# A frame's measurement this far (fraction of the frame width) from the prediction is a
# false match: the cameras can't jump.
MAX_CORRECTION = 0.06
OUTLIER_SECONDS = 0.3  # a measurement is checked against its neighbours this far away
GAP_SECONDS = 0.6  # measurements this far apart: predict from the last one, not a tie
PIN_TOLERANCE_PX = 4.0  # a measurement this close to the pins (at the pins) refines them
OUTLIER_PX = 2.0  # never drop a measurement for disagreeing by less than this
# Filling a gap through the camera motion, when the motion from both sides agrees this
# well; otherwise between what the measurements showed on screen.
GAP_AGREE_PX = 3.0
INSET = 0.25  # reference points: the frame's corners, this far in


class AlignmentFailed(Exception):
    pass


@dataclass
class Tie:
    """A known alignment of A's frame ``a`` and B's frame ``b``: ``homography`` maps B's
    pixels to A's. ``points_a`` / ``points_b`` are the coach's pins, if any."""

    a: int
    b: int
    homography: np.ndarray
    pinned: bool = False
    points_a: list[tuple[float, float]] = field(default_factory=list)
    points_b: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "a": self.a,
            "b": self.b,
            "homography": np.asarray(self.homography, float).ravel().tolist(),
            "pinned": self.pinned,
            "points_a": [tuple(map(float, p)) for p in self.points_a],
            "points_b": [tuple(map(float, p)) for p in self.points_b],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Tie:
        return cls(
            int(data["a"]),
            int(data["b"]),
            np.array(data["homography"], float).reshape(3, 3),
            bool(data.get("pinned", False)),
            [tuple(p) for p in data.get("points_a", [])],
            [tuple(p) for p in data.get("points_b", [])],
        )


def tie_from_pins(points_a, points_b) -> np.ndarray:
    """B -> A homography through matching points: shift, zoom and rotation from 2 or 3
    pairs, a full homography from 4 or more."""
    a = np.asarray(points_a, float).reshape(-1, 2)
    b = np.asarray(points_b, float).reshape(-1, 2)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("Pin at least two points in each run")
    if len(a) >= 4:
        h = fit_homography(b, a)
        if h is not None:
            return h
    return fit_similarity(b, a)


# --- matching one pair of frames -------------------------------------------------------


@dataclass
class Frame:
    """A grayscale frame prepared for matching across runs."""

    small: np.ndarray  # downscaled, float32
    mask: np.ndarray  # True on background (not the skier)
    factor: int
    size: tuple[int, int]  # full-resolution (width, height)

    @property
    def shape(self) -> tuple[int, int]:
        return self.small.shape

    @property
    def to_small(self) -> np.ndarray:
        return scaling(self.factor)


def prepare(gray: np.ndarray, box=None, factor: int | None = None) -> Frame:
    if factor is None:
        factor = downscale_factor(gray.shape[1], REGISTER_WIDTH)
    small = downscale(gray, factor)
    return Frame(
        small, skier_mask(small.shape, box, factor), factor, (gray.shape[1], gray.shape[0])
    )


_windows: dict[tuple[int, int], np.ndarray] = {}
_grids: dict[tuple[int, int], list[tuple[int, int]]] = {}


def _centres(shape: tuple[int, int]) -> list[tuple[int, int]]:
    if shape not in _grids:
        _grids[shape] = patch_centres(shape, PATCH_STEP)
    return _grids[shape]


def _spectrum(small: np.ndarray, mask: np.ndarray) -> np.ndarray:
    shape = small.shape
    if shape not in _windows:
        _windows[shape] = np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)
    usable = mask if mask.any() else np.ones(shape, bool)
    centred = (small - small[usable].mean()) * usable
    return np.fft.rfft2(centred * _windows[shape])


def _warp_into(a: Frame, b: Frame, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B's downscaled frame seen through ``h`` (B full px -> A full px) on A's downscaled
    frame, and where it shows B's background."""
    small_h = a.to_small @ h @ np.linalg.inv(b.to_small)
    taps = homography_taps(small_h, (b.shape[1], b.shape[0]), (a.shape[1], a.shape[0]))
    return taps.gather(b.small) * taps.inside, taps.all_of(b.mask)


def _corners(size: tuple[int, int], inset: float = INSET) -> np.ndarray:
    w, h = size
    return np.array(
        [[inset * w, inset * h], [(1 - inset) * w, inset * h], [(1 - inset) * w, (1 - inset) * h],
         [inset * w, (1 - inset) * h]]
    )  # fmt: skip


def _distance(h1: np.ndarray, h2: np.ndarray, points: np.ndarray) -> float:
    """Largest distance between where two homographies send ``points``."""
    d = apply_homography(h1, points) - apply_homography(h2, points)
    return float(np.nanmax(np.linalg.norm(d, axis=1))) if np.isfinite(d).any() else np.inf


@dataclass
class Match:
    homography: np.ndarray  # B's frame pixels -> A's frame pixels
    patches: int  # background patches that agree
    misfit: float  # their RMS disagreement, full-resolution px
    overlap: float  # fraction of A's frame that B's frame covers


def register(a: Frame, b: Frame, guess: np.ndarray) -> Match | None:
    """Refine ``guess`` (B px -> A px) by matching B's background against A's. None when
    the frames hardly overlap or too few patches agree."""
    h = np.asarray(guess, np.float64)
    corners = _corners(b.size)
    result = None
    for round_ in range(ITERATIONS):
        warped, usable = _warp_into(a, b, h)
        overlap = float(usable.mean())
        if overlap < MIN_OVERLAP:
            return None
        shift = (0.0, 0.0)
        if round_ == 0:  # the guess may be off by more than a patch can see
            found, quality = _correlate(
                _spectrum(a.small, a.mask), _spectrum(warped, usable), a.shape
            )
            if quality >= MIN_QUALITY:
                shift = tuple(found)
        src, dst = match_patches(a.small, a.mask, warped, usable, shift, _centres(a.shape))
        if len(src) < MIN_MATCHES:
            return None
        # Always fit the zoom too: a small zoom error hides in the patches' noise but
        # puts the gates at the frame's edges off by a pixel. Nothing here can drift.
        fitted = simplest_fit(
            to_full(src, a.factor), to_full(dst, a.factor), noise_px=0.0, shift_only=False
        )
        if fitted is None:
            return None
        correction, keep, misfit = fitted
        if keep.sum() < MIN_MATCHES:
            return None
        refined = correction @ h
        refined /= refined[2, 2]
        moved = _distance(refined, h, corners)
        h = refined
        result = Match(h, int(keep.sum()), misfit, overlap)
        if moved < CONVERGED_PX:
            break
    return result


def _about_centres(a: Frame, b: Frame, zoom: float) -> np.ndarray:
    """B -> A: B's centre onto A's centre, zoomed by ``zoom``."""
    (wa, ha), (wb, hb) = a.size, b.size
    return translation(wa / 2, ha / 2) @ np.diag([zoom, zoom, 1.0]) @ translation(-wb / 2, -hb / 2)


def initial_tie(a: Frame, b: Frame) -> Match | None:
    """Find B's frame in A's when both cameras point at about the same place but may be
    zoomed differently: try zoom ratios, then fully match the few with the clearest
    correlation and keep the best-supported one.

    Across two runs (other light, other snow) the global correlation is much weaker
    than between frames of one run, so it only ranks the candidates: the patch match
    decides, and a tie must be a strong one."""
    spectrum_a = _spectrum(a.small, a.mask)
    candidates = []
    for zoom in ZOOMS:
        guess = _about_centres(a, b, zoom)
        warped, usable = _warp_into(a, b, guess)
        if usable.mean() < MIN_OVERLAP:
            continue
        shift, quality = _correlate(spectrum_a, _spectrum(warped, usable), a.shape)
        candidates.append((quality, translation(*(np.asarray(shift) * a.factor)) @ guess))
    candidates.sort(key=lambda c: -c[0])
    best = None
    for _, guess in candidates[:TIE_CANDIDATES]:
        match = register(a, b, guess)
        if match is None or match.patches < STRONG_PATCHES or match.misfit > STRONG_MISFIT_PX:
            continue
        if best is None or match.patches / (match.misfit + 0.3) > best.patches / (
            best.misfit + 0.3
        ):
            best = match
    return best


# --- whole runs -----------------------------------------------------------------------


def synced_pairs(times_a, times_b, offset_a: float, offset_b: float) -> np.ndarray:
    """(N, 2) frame pairs (a, b) shown together when A at ``offset_a`` and B at
    ``offset_b`` seconds show at the same moment: every A frame while B is running,
    with B's nearest frame (see ui.sync.SyncedPair.frame_in)."""
    times_a, times_b = np.asarray(times_a, float), np.asarray(times_b, float)
    if len(times_a) == 0 or len(times_b) == 0:
        return np.zeros((0, 2), int)
    step_b = float(np.median(np.diff(times_b))) if len(times_b) > 1 else 0.04
    in_b = times_a - offset_a + offset_b
    b = np.searchsorted(times_b, in_b + step_b / 2, side="right") - 1
    inside = (in_b >= times_b[0] - step_b / 2) & (in_b <= times_b[-1] + step_b / 2)
    a = np.flatnonzero(inside)
    return np.stack([a, np.clip(b[inside], 0, len(times_b) - 1)], axis=1)


@dataclass
class Alignment:
    """B laid over A for every synced frame pair, from align_runs."""

    pairs: np.ndarray  # (N, 2) A and B frames, A increasing
    course: np.ndarray  # (N, 3, 3) smoothed course map W (B's frame 0 -> A's frame 0)
    measured: np.ndarray  # (N,) bool: the pair itself was matched
    misfit: np.ndarray  # (N,) RMS patch misfit in px, NaN where not measured
    patches: np.ndarray  # (N,) agreeing patches, 0 where not measured
    camera_a: np.ndarray  # (T_A, 3, 3) A's camera motion
    camera_b: np.ndarray  # (T_B, 3, 3)
    ties: list[Tie]
    fps: float
    offsets: tuple[float, float] = (0.0, 0.0)  # the sync it was made for

    def _row(self, a: int) -> int:
        frames = self.pairs[:, 0]
        i = int(np.searchsorted(frames, a))
        if i >= len(frames):
            return len(frames) - 1
        if i > 0 and a - frames[i - 1] < frames[i] - a:
            return i - 1
        return i

    def course_at(self, a: int) -> np.ndarray:
        return self.course[self._row(a)]

    def display(self, a: int, b: int) -> np.ndarray:
        """B's frame b -> A's frame a, in full-resolution pixels."""
        a = min(max(a, 0), len(self.camera_a) - 1)
        b = min(max(b, 0), len(self.camera_b) - 1)
        h = np.linalg.inv(self.camera_a[a]) @ self.course_at(a) @ self.camera_b[b]
        return h / h[2, 2]

    def accuracy(self, a: int) -> float | None:
        """Typical misfit (px) of the frames measured around A's frame ``a``; None when
        none were (the overlay is only predicted there)."""
        if not len(self.pairs):
            return None
        row = self._row(a)
        if abs(int(self.pairs[row, 0]) - a) > 1:
            return None  # outside the frames B runs alongside
        reach = max(int(round(OUTLIER_SECONDS * self.fps)), 1)
        span = slice(max(row - reach, 0), row + reach + 1)
        values = self.misfit[span][self.measured[span]]
        return float(np.median(values)) if len(values) else None


def _mapped(course: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(m, 4, 2): where each of the course maps (m, 3, 3) sends the points ``q``."""
    homogeneous = np.c_[q, np.ones(len(q))].T  # (3, 4)
    mapped = np.einsum("nij,jk->nik", course, homogeneous)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (mapped[:, :2] / mapped[:, 2:]).transpose(0, 2, 1)


def _outliers(
    course: np.ndarray, measured: np.ndarray, trusted: np.ndarray, points: np.ndarray, reach: int
) -> np.ndarray:
    """Which measurements to keep. ``course`` (N, 3, 3) holds the measured maps and
    ``points`` (N, 4, 2) where in B's frame 0 each pair's view is. A weak measurement that
    disagrees with its neighbours (within ``reach`` pairs) is a false match and dropped;
    ``trusted`` ones (pins, strong matches) are never dropped: comparing course maps goes
    through the camera motion, which can be wrong where a direct match is right."""
    kept = measured.copy()
    valid = np.flatnonzero(measured)
    for k in valid:
        if trusted[k]:
            continue
        lo = np.searchsorted(valid, k - reach)
        hi = np.searchsorted(valid, k + reach, side="right")
        near = valid[lo:hi]
        if len(near) < 3:
            continue  # too few to outvote it
        mapped = _mapped(course[near], points[k])
        centre = np.median(mapped, axis=0)
        error = np.linalg.norm(mapped - centre, axis=2).max(axis=1)
        spread = 1.4826 * np.median(error)
        own = error[np.flatnonzero(near == k)[0]]
        if own > max(3 * spread, OUTLIER_PX):
            kept[k] = False
    return kept


def _lerp(first: np.ndarray, second: np.ndarray, f: float) -> np.ndarray:
    return (1 - f) * first + f * second


def align_runs(
    frame_a: Callable[[int], np.ndarray],
    frame_b: Callable[[int], np.ndarray],
    pairs: np.ndarray,
    camera_a: np.ndarray,
    camera_b: np.ndarray,
    fps: float,
    boxes_a: np.ndarray | None = None,
    boxes_b: np.ndarray | None = None,
    ties: list[Tie] | None = None,
    sync_row: int = 0,
    stride: int = 1,
    reliable_a: np.ndarray | None = None,
    reliable_b: np.ndarray | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    on_tie: Callable[[Tie], None] | None = None,
) -> Alignment:
    """Align B to A for every pair in ``pairs`` ((N, 2) synced A and B frames, A
    increasing; see synced_pairs). ``frame_a`` / ``frame_b`` return grayscale frames,
    ``camera_a`` / ``camera_b`` are the runs' camera homographies (core.video.motion)
    and ``boxes_*`` the skiers' boxes, masked out of the matching. ``reliable_*`` say
    where that motion was measured reliably (default: everywhere).

    Without a pinned tie in ``ties``, the runs are first tied automatically at
    ``pairs[sync_row]`` (or close to it). Every ``stride``-th pair is matched."""
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    if not len(pairs):
        raise AlignmentFailed("The two runs don't overlap in time with this sync.")
    camera_a = np.asarray(camera_a, np.float64)
    camera_b = np.asarray(camera_b, np.float64)
    n = len(pairs)
    steady_a = np.ones(len(camera_a), bool) if reliable_a is None else np.asarray(reliable_a, bool)
    steady_b = np.ones(len(camera_b), bool) if reliable_b is None else np.asarray(reliable_b, bool)

    def steady(row: int) -> bool:
        a, b = (int(v) for v in pairs[row])
        return bool(steady_a[min(a, len(steady_a) - 1)] and steady_b[min(b, len(steady_b) - 1)])

    def box(boxes, i):
        return boxes[i] if boxes is not None and 0 <= i < len(boxes) else None

    sizes: dict[str, tuple[int, int]] = {}

    def frames(row: int) -> tuple[Frame, Frame]:
        a, b = (int(v) for v in pairs[row])
        fa, fb = prepare(frame_a(a), box(boxes_a, a)), prepare(frame_b(b), box(boxes_b, b))
        sizes["a"], sizes["b"] = fa.size, fb.size
        return fa, fb

    def course_of(row: int, h: np.ndarray) -> np.ndarray:
        a, b = (int(v) for v in pairs[row])
        return camera_a[a] @ h @ np.linalg.inv(camera_b[b])

    def display(row: int, course: np.ndarray) -> np.ndarray:
        a, b = (int(v) for v in pairs[row])
        return np.linalg.inv(camera_a[a]) @ course @ camera_b[b]

    rows_of_a = {int(a): row for row, (a, _) in enumerate(pairs)}
    ties = [t for t in (ties or []) if t.pinned or t.a in rows_of_a]
    if not any(t.pinned for t in ties):
        ties = [t for t in ties if t.pinned]
        sync_row = min(max(sync_row, 0), n - 1)
        reach = max(int(fps), 1)  # look up to a second away from the sync point
        candidates = sorted(range(n), key=lambda r: abs(r - sync_row))
        for row in candidates[: 2 * reach : max(int(fps) // 10, 1)]:
            if cancelled():
                raise Cancelled
            match = initial_tie(*frames(row))
            if match is not None:
                a, b = (int(v) for v in pairs[row])
                ties.append(Tie(a, b, match.homography))
                break
        else:
            raise AlignmentFailed(
                "Couldn't find the same view in both runs around the sync point. "
                "Pin a few gates to line them up."
            )
    tie_courses = [
        (t, camera_a[t.a] @ t.homography @ np.linalg.inv(camera_b[t.b]))
        for t in ties
        if t.a < len(camera_a) and t.b < len(camera_b)
    ]
    if on_tie is not None:
        on_tie(ties[0])

    course = np.tile(np.eye(3), (n, 1, 1))
    weights = np.zeros(n)
    pinned = np.zeros(n, bool)
    strong = np.zeros(n, bool)
    shown = np.tile(np.eye(3), (n, 1, 1))  # measured: B's frame -> A's frame
    misfit = np.full(n, np.nan)
    patches = np.zeros(n, int)
    pins_at = {rows_of_a[t.a]: (t, c) for t, c in tie_courses if t.pinned and t.a in rows_of_a}
    gap = max(int(GAP_SECONDS * fps), 2)
    rows = sorted(set(range(0, n, max(stride, 1))) | set(pins_at))

    def measure(row: int, guess: np.ndarray) -> bool:
        fa, fb = frames(row)
        match = register(fa, fb, guess)
        corners = _corners(fb.size)
        max_jump = MAX_CORRECTION * fa.size[0]
        if row in pins_at:
            tie, pin_course = pins_at[row]
            pin_h = display(row, pin_course)
            pts_b = np.asarray(tie.points_b, float).reshape(-1, 2)
            if (
                match is None
                or not len(pts_b)
                or _distance(match.homography, pin_h, pts_b) > PIN_TOLERANCE_PX
            ):
                match = Match(pin_h, MIN_MATCHES, 0.0, 1.0)
            pinned[row] = True
        elif match is not None:
            strong[row] = match.patches >= STRONG_PATCHES and match.misfit <= STRONG_MISFIT_PX
            if match.misfit > MAX_MISFIT_PX or (
                not strong[row] and _distance(match.homography, guess, corners) > max_jump
            ):
                match, strong[row] = None, False
        if match is None:
            return False
        shown[row] = match.homography
        course[row] = course_of(row, match.homography)
        weights[row] = match.patches / (match.misfit**2 + 0.25) if not pinned[row] else 1.0
        misfit[row] = match.misfit
        patches[row] = match.patches
        return True

    def fill() -> np.ndarray:
        """Course maps for every pair: measured ones as they are, the others from the
        nearest measurements on either side."""
        out = course.copy()
        valid = np.flatnonzero(weights > 0)
        if not len(valid):
            return out
        corners = _corners(sizes["b"])
        for k in np.flatnonzero(weights <= 0):
            left, right = valid[valid < k][-1:], valid[valid > k][:1]
            side = np.array([*left, *right])
            # Through the camera motion, from each side (where B's view is on the slope).
            through = _mapped(course[side], points[k])
            if len(side) == 2:
                f = (k - side[0]) / (side[1] - side[0])
                agree = np.nanmax(np.linalg.norm(through[0] - through[1], axis=1))
                if agree <= GAP_AGREE_PX:
                    h = fit_homography(points[k], _lerp(through[0], through[1], f))
                    if h is not None:
                        out[k] = h
                        continue
                # The motion disagrees across the gap (it slipped in spray or a fast
                # pan): interpolate what the measurements showed on screen instead.
                ends = [apply_homography(shown[i], corners) for i in side]
                on_screen = fit_homography(corners, _lerp(ends[0], ends[1], f))
            elif steady(k) and steady(int(side[0])):
                out[k] = course[side[0]]
                continue
            else:  # past the last measurement, with unsure motion: hold it on screen
                on_screen = shown[side[0]]
            out[k] = course_of(k, on_screen if on_screen is not None else shown[side[0]])
        return out

    last_row = None
    for done, row in enumerate(rows):
        if cancelled():
            raise Cancelled
        a = int(pairs[row, 0])
        if last_row is not None and row - last_row <= gap:
            if steady(row) and steady(last_row):  # follow both cameras' motion
                guess = display(row, course[last_row])
            else:  # one camera's motion is unsure: assume the overlay stays put on screen
                guess = shown[last_row]
        else:  # from the tie nearest in time
            guess = display(row, min(tie_courses, key=lambda tc: abs(tc[0].a - a))[1])
        if measure(row, guess):
            last_row = row
        if progress is not None and (done % 10 == 0 or done == len(rows) - 1):
            progress(done + 1, len(rows))

    if "b" not in sizes:
        frames(rows[0] if rows else 0)
    view = _corners(sizes["b"])
    # Where each pair's view of B is, in B's frame 0: course maps are compared there.
    points = np.array([apply_homography(camera_b[int(b)], view) for b in pairs[:, 1]])
    reach = max(int(round(OUTLIER_SECONDS * fps)), 2)

    def drop_outliers() -> None:
        kept = _outliers(course, weights > 0, pinned | strong, points, reach)
        weights[~kept] = 0

    drop_outliers()
    # A second try for the frames that didn't match, now with a guess from both sides
    # (the first try only had the frames before).
    if (weights > 0).any():
        filled = fill()
        retried = False
        for row in rows:
            if weights[row] <= 0:
                if cancelled():
                    raise Cancelled
                retried |= measure(row, display(row, filled[row]))
        if retried:
            drop_outliers()
    else:  # nothing matched: the ties alone
        for tie, tie_course in tie_courses:
            row = rows_of_a.get(tie.a)
            if row is not None:
                course[row], weights[row] = tie_course, 1.0
                shown[row] = display(row, tie_course)
        if not (weights > 0).any():
            course[0], weights[0] = tie_courses[0][1], 1.0
            shown[0] = display(0, tie_courses[0][1])
    measured = (weights > 0) & ~np.isnan(misfit)  # not the ties-only fallback
    misfit[~measured] = np.nan
    patches[~measured] = 0
    return Alignment(pairs, fill(), measured, misfit, patches, camera_a, camera_b, ties, fps)


# --- storage --------------------------------------------------------------------------


def overlay_path(video_a: str | Path, video_b: str | Path) -> Path:
    video_a = Path(video_a)
    return video_a.with_name(video_a.name + OVERLAY_SUFFIX.format(Path(video_b).name))


def save_alignment(path: str | Path, alignment: Alignment) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    meta = {
        "version": FORMAT_VERSION,
        "fps": alignment.fps,
        "offsets": tuple(map(float, alignment.offsets)),
        "ties": [t.to_dict() for t in alignment.ties],
    }
    np.savez_compressed(
        tmp,
        pairs=alignment.pairs,
        course=alignment.course,
        measured=alignment.measured,
        misfit=alignment.misfit,
        patches=alignment.patches,
        camera_a=alignment.camera_a,
        camera_b=alignment.camera_b,
        meta=np.array([repr(meta)]),
    )
    tmp.replace(path)


def load_alignment(path: str | Path) -> Alignment | None:
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as data:
        meta = ast.literal_eval(str(data["meta"][0]))
        if meta.get("version", 0) > FORMAT_VERSION:
            raise ValueError("Overlay file is from a newer version of the app")
        return Alignment(
            data["pairs"],
            data["course"],
            data["measured"],
            data["misfit"],
            data["patches"],
            data["camera_a"],
            data["camera_b"],
            [Tie.from_dict(t) for t in meta.get("ties", [])],
            float(meta["fps"]),
            tuple(meta.get("offsets", (0.0, 0.0))),
        )
