"""Lining up two runs for the overlay, in the background (see core.video.registration)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from skianalys.core.pose.track import load_track
from skianalys.core.video import VideoDecoder
from skianalys.core.video.motion import MIN_QUALITY, Cancelled, estimate_camera_motion
from skianalys.core.video.registration import (
    Alignment,
    AlignmentFailed,
    Tie,
    align_runs,
    overlay_path,
    save_alignment,
    synced_pairs,
)

log = logging.getLogger(__name__)

DECODER_FRAMES = 64  # cached decoded frames per clip: covers stepping back over a keyframe gap


@dataclass
class RunInput:
    """What the job needs of one run."""

    path: Path
    times: np.ndarray  # (T,) seconds of each frame
    boxes: np.ndarray | None = None  # the tracked skier, masked out of the matching
    camera: np.ndarray | None = None  # (T, 3, 3) camera motion, if measured already
    reliable: np.ndarray | None = None

    @classmethod
    def load(cls, path: Path, times) -> RunInput:
        """The run's tracking (boxes, camera motion) from its pose file, if any."""
        run = cls(Path(path), np.asarray(times, float))
        try:
            track = load_track(path)
        except Exception:
            log.exception("Could not read tracking for %s", path)
            track = None
        if track is not None and len(track) == len(run.times):
            run.boxes = track.boxes
            if track.camera is not None and track.camera.ndim == 3:
                run.camera = track.camera
                run.reliable = track.camera_quality >= MIN_QUALITY
        return run


@dataclass
class AlignRequest:
    a: RunInput
    b: RunInput
    offsets: tuple[float, float]  # each clip's time at the sync point
    fps: float
    ties: list[Tie] = field(default_factory=list)


class AlignJob(QThread):
    """``progress(text, done, total)``, ``preview(alignment)`` once the runs are tied
    (a first, rougher overlay to show meanwhile), then ``succeeded(alignment)`` or
    ``failed(message)`` (an empty message means it was cancelled)."""

    progress = Signal(str, int, int)
    preview = Signal(object)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, request: AlignRequest, parent=None) -> None:
        super().__init__(parent)
        self.request = request
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            alignment = self.work()
            save_alignment(overlay_path(self.request.a.path, self.request.b.path), alignment)
            self.succeeded.emit(alignment)
        except Cancelled:
            self.failed.emit("")
        except AlignmentFailed as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # report anything (unreadable file, ...)
            log.exception("Lining up the runs failed")
            self.failed.emit(str(exc))

    def _camera(self, run: RunInput, decoder: VideoDecoder, role: str):
        if run.camera is not None:
            return run.camera, run.reliable
        motion = estimate_camera_motion(
            decoder.frame,
            len(decoder),
            run.boxes,
            progress=lambda done, total: self.progress.emit(
                f"Measuring camera motion of {role}", done, total
            ),
            cancelled=lambda: self._cancel,
        )
        return motion.homographies, motion.reliable

    def work(self) -> Alignment:
        r = self.request
        with (
            VideoDecoder(r.a.path, pixel_format="gray", cache_size=DECODER_FRAMES) as da,
            VideoDecoder(r.b.path, pixel_format="gray", cache_size=DECODER_FRAMES) as db,
        ):
            camera_a, reliable_a = self._camera(r.a, da, "A")
            camera_b, reliable_b = self._camera(r.b, db, "B")
            pairs = synced_pairs(r.a.times, r.b.times, *r.offsets)
            if not len(pairs):
                raise AlignmentFailed("The two runs don't overlap in time with this sync.")
            sync_row = int(np.argmin(np.abs(r.a.times[pairs[:, 0]] - r.offsets[0])))

            def on_tie(tie: Tie) -> None:
                # A first overlay from the tie and the camera motion alone.
                course = camera_a[tie.a] @ tie.homography @ np.linalg.inv(camera_b[tie.b])
                n = len(pairs)
                self.preview.emit(
                    Alignment(
                        pairs,
                        np.repeat(course[None], n, axis=0),
                        np.zeros(n, bool),
                        np.full(n, np.nan),
                        np.zeros(n, int),
                        camera_a,
                        camera_b,
                        [tie],
                        r.fps,
                        r.offsets,
                    )
                )

            alignment = align_runs(
                da.frame,
                db.frame,
                pairs,
                camera_a,
                camera_b,
                r.fps,
                r.a.boxes,
                r.b.boxes,
                ties=r.ties,
                sync_row=sync_row,
                reliable_a=reliable_a,
                reliable_b=reliable_b,
                progress=lambda done, total: self.progress.emit("Lining up gates", done, total),
                cancelled=lambda: self._cancel,
                on_tie=on_tie,
            )
        alignment.offsets = tuple(map(float, r.offsets))
        return alignment
