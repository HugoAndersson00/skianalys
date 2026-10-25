"""Tracking one skier through a clip, and storing the raw result next to the video."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from skianalys.core.pose.skeleton import K

POSE_SUFFIX = ".skianalys.pose.npz"
FORMAT_VERSION = 1

# Where a frame's pose came from.
NONE, DETECTED, FOLLOWED = 0, 1, 2

OK_SCORE = 0.3  # below this mean confidence, the skeleton is probably not a person
LOST_AFTER = 10  # frames without a believable skeleton before searching the whole frame


@dataclass
class PoseTrack:
    """Raw model output for every frame of a clip; NaN where nothing was found."""

    keypoints: np.ndarray  # (T, 17, 2) float32, video pixels
    scores: np.ndarray  # (T, 17) float32
    boxes: np.ndarray  # (T, 4) float32
    source: np.ndarray  # (T,) uint8: NONE, DETECTED or FOLLOWED
    meta: dict = field(default_factory=dict)
    times: np.ndarray | None = None  # (T,) seconds per frame, so analysis needn't open the video
    camera: np.ndarray | None = None  # (T, 3, 3) camera homographies, see core.video.motion
    camera_quality: np.ndarray | None = None  # (T,) match quality of those offsets

    @classmethod
    def empty(cls, frames: int) -> PoseTrack:
        return cls(
            keypoints=np.full((frames, K, 2), np.nan, np.float32),
            scores=np.zeros((frames, K), np.float32),
            boxes=np.full((frames, 4), np.nan, np.float32),
            source=np.zeros(frames, np.uint8),
        )

    def __len__(self) -> int:
        return len(self.source)

    @property
    def coverage(self) -> float:
        return float((self.source != NONE).mean()) if len(self) else 0.0


def pose_path(video: str | Path) -> Path:
    video = Path(video)
    return video.with_name(video.name + POSE_SUFFIX)


def save_track(video: str | Path, track: PoseTrack) -> None:
    path = pose_path(video)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        keypoints=track.keypoints,
        scores=track.scores,
        boxes=track.boxes,
        source=track.source,
        meta=np.array([repr({**track.meta, "version": FORMAT_VERSION})]),
        **{
            name: value
            for name, value in (
                ("times", track.times),
                ("camera", track.camera),
                ("camera_quality", track.camera_quality),
            )
            if value is not None
        },
    )
    tmp.replace(path)


def load_track(video: str | Path) -> PoseTrack | None:
    path = pose_path(video)
    if not path.exists():
        return None
    import ast

    with np.load(path) as data:
        meta = ast.literal_eval(str(data["meta"][0]))
        if meta.get("version", 0) > FORMAT_VERSION:
            raise ValueError("Tracking file is from a newer version of the app")
        optional = {
            name: data[name] if name in data.files else None
            for name in ("times", "camera", "camera_quality")
        }
        return PoseTrack(
            data["keypoints"], data["scores"], data["boxes"], data["source"], meta, **optional
        )


# --- tracking -----------------------------------------------------------------------------


class TrackingCancelled(Exception):
    pass


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _center(box: np.ndarray) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def box_from_keypoints(kps: np.ndarray, scores: np.ndarray, shape, pad: float = 0.25):
    """A box around the confident keypoints, enlarged by ``pad`` on each side."""
    good = kps[scores > OK_SCORE]
    if len(good) < 4:
        return None
    (x1, y1), (x2, y2) = good.min(0), good.max(0)
    w, h = x2 - x1, y2 - y1
    height, width = shape[:2]
    return np.array(
        [
            max(0, x1 - pad * w),
            max(0, y1 - pad * h),
            min(width, x2 + pad * w),
            min(height, y2 + pad * h),
        ],
        np.float32,
    )


def nearest_box(boxes: np.ndarray, point) -> int | None:
    """The box containing ``point`` (the smallest, if several), else the nearest one."""
    if len(boxes) == 0:
        return None
    x, y = point
    inside = [i for i, b in enumerate(boxes) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    if inside:
        return min(inside, key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
    distances = [np.hypot(*(_center(b) - point)) for b in boxes]
    return int(np.argmin(distances))


class _Follower:
    """Follows one person frame by frame in one direction (see track_clip)."""

    def __init__(self, detect, pose, start_box: np.ndarray, det_every: int):
        self.detect, self.pose, self.det_every = detect, pose, det_every
        self.box = start_box
        self.kps = self.scores = None
        self.lost = 0
        self.last_center = _center(start_box)
        self.count = 0

    def step(self, image: np.ndarray):
        """Pose for the next frame: (keypoints, scores, box, source) or None."""
        first = self.count == 0
        self.count += 1
        chosen = None
        if self.box is None or first or self.lost or self.count % self.det_every == 0:
            boxes, _ = self.detect(image)
            if self.box is not None:
                overlaps = [_iou(b, self.box) for b in boxes]
                if overlaps and max(overlaps) > 0.1:
                    chosen = boxes[int(np.argmax(overlaps))]
            elif len(boxes):  # lost: take the person nearest to where the skier was
                chosen = boxes[nearest_box(boxes, self.last_center)]
        if chosen is not None:
            box, source = chosen, DETECTED
        elif self.kps is not None and self.lost < LOST_AFTER:
            box = box_from_keypoints(self.kps, self.scores, image.shape)
            source = FOLLOWED
        else:
            box = None
        if box is None:
            self._lose()
            return None
        kps, scores = self.pose(image, box)
        if scores.mean() < OK_SCORE:
            self._lose(keep_box=box)
            return None
        self.lost = 0
        self.box, self.kps, self.scores = box, kps, scores
        self.last_center = _center(box)
        return kps, scores, box, source

    def _lose(self, keep_box=None) -> None:
        self.lost += 1
        if keep_box is not None:
            self.box = keep_box
        if self.lost >= LOST_AFTER:  # search the whole frame next time
            self.box = self.kps = self.scores = None
            self.lost = 0


def track_clip(
    frame: Callable[[int], np.ndarray],
    frames: int,
    detect,
    pose,
    start: int,
    target: tuple[float, float],
    det_every: int = 5,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> PoseTrack:
    """Track the person at ``target`` (video pixels) on frame ``start``: forward to the
    end of the clip, then backwards to its start.

    ``frame(i)`` returns frame i as BGR; ``detect`` and ``pose`` are the models (see
    estimator). The detector runs every ``det_every`` frames (and whenever the skier is
    lost); in between, the box comes from the previous skeleton, which the spike showed
    is faster and as accurate.
    """
    began = time.perf_counter()
    image = frame(start)
    boxes, _ = detect(image)
    index = nearest_box(boxes, target)
    if index is None or not _near(boxes[index], target, image.shape):
        raise ValueError("No person found where you clicked. Try a frame where the skier is clear.")
    start_box = boxes[index]

    track = PoseTrack.empty(frames)
    order = [*range(start, frames), *range(start - 1, -1, -1)]
    follower = _Follower(detect, pose, start_box, det_every)
    for done, i in enumerate(order):
        if cancelled():
            raise TrackingCancelled
        if i == start - 1:  # backward pass: start again from the clicked person
            follower = _Follower(detect, pose, start_box, det_every)
        result = follower.step(image if i == start else frame(i))
        if result is not None:
            kps, scores, box, source = result
            track.keypoints[i], track.scores[i], track.boxes[i] = kps, scores, box
            track.source[i] = source
        if progress and (done % 10 == 0 or done == len(order) - 1):
            progress(done + 1, len(order))
    track.meta = {
        "start": start,
        "target": tuple(map(float, target)),
        "det_every": det_every,
        "seconds": round(time.perf_counter() - began, 1),
    }
    return track


def _near(box: np.ndarray, point, shape) -> bool:
    """Whether the click is on or close to the box (within 10 % of the frame size)."""
    x, y = point
    margin = 0.1 * max(shape[:2])
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin
