"""Tracking a skier in the background, so the app stays usable meanwhile."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from skianalys.core.pose.models import DETECTOR, POSE, download_model, find_model
from skianalys.core.pose.track import TrackingCancelled, save_track, track_clip
from skianalys.core.video import VideoDecoder

log = logging.getLogger(__name__)

DECODER_CACHE = 128 * 2**20  # this job's own decoder, next to the player's


class PoseJob(QThread):
    """Downloads the models if needed, tracks the skier, saves the result.

    ``progress(text, done, total)``; then ``succeeded(track)`` or ``failed(message)``
    (an empty message means it was cancelled).
    """

    progress = Signal(str, int, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, video: str | Path, start: int, target: tuple[float, float], parent=None):
        super().__init__(parent)
        self.video = Path(video)
        self.start_frame = start
        self.target = target
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        # Imported here: onnxruntime and OpenCV take a while to load, and only tracking
        # needs them, so app start stays fast.
        from skianalys.core.pose.estimator import Detector, PoseModel

        try:
            paths = []
            for spec in (DETECTOR, POSE):
                path = find_model(spec)
                if path is None:
                    text = f"Downloading pose model (once, about {spec.size_mb} MB)"
                    self.progress.emit(text, 0, 0)
                    path = download_model(
                        spec,
                        lambda done, total, t=text: self.progress.emit(t, done >> 10, total >> 10),
                    )
                paths.append(path)
                if self._cancel:
                    raise TrackingCancelled
            detect, pose = Detector(paths[0]), PoseModel(paths[1])
            with VideoDecoder(self.video, pixel_format="bgr24", cache_bytes=DECODER_CACHE) as dec:
                track = track_clip(
                    dec.frame,
                    len(dec),
                    detect,
                    pose,
                    self.start_frame,
                    self.target,
                    progress=lambda done, total: self.progress.emit("Tracking", done, total),
                    cancelled=lambda: self._cancel,
                )
                track.times = np.array([dec.info.time_of(i) for i in range(len(dec))])
            save_track(self.video, track)
            self.succeeded.emit(track)
        except TrackingCancelled:
            self.failed.emit("")
        except Exception as exc:  # report anything (missing network, bad file, ...)
            log.exception("Tracking failed")
            self.failed.emit(str(exc))
