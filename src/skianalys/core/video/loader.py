"""Background frame decoding so the UI never blocks on the decoder."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from skianalys.core.video.decoder import VideoDecoder

log = logging.getLogger(__name__)

FrameCallback = Callable[[int, np.ndarray], None]


class FrameLoader:
    """Decodes frames on a worker thread so the caller never waits for the decoder.

    ``request(index)`` returns the image at once if it is already converted ("ready");
    otherwise it queues the decode and the image arrives later via ``on_frame``, which is
    called on the worker thread. Only the newest queued request is served, so fast
    scrubbing never builds a queue.

    When idle, the worker works ahead in the direction of travel: first it converts the
    next few frames into ready images (so playback and stepping need no round trip), then
    it decodes further ahead into the decoder's cache: the next frames when moving
    forward, the previous group of pictures (GOP) when moving backwards.
    """

    READY_AHEAD = 6  # converted frames kept ready in the direction of travel
    PREFETCH_AHEAD = 12  # decoded (not yet converted) frames ahead when moving forward

    def __init__(self, path: str | Path, on_frame: FrameCallback, **decoder_args) -> None:
        self.decoder = VideoDecoder(path, **decoder_args)
        self.info = self.decoder.info
        self._on_frame = on_frame
        self._cond = threading.Condition()
        self._ready: dict[int, np.ndarray] = {}
        self._pending: int | None = None
        self._position = 0
        self._direction = 1
        self._prefetch_enabled = True
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="FrameLoader", daemon=True)
        self._thread.start()

    def request(self, index: int) -> np.ndarray | None:
        """Return the frame if it is ready now; otherwise queue it for ``on_frame``."""
        with self._cond:
            if index != self._position:
                self._direction = 1 if index > self._position else -1
            self._position = index
            self._prefetch_enabled = True
            image = self._ready.get(index)
            self._pending = None if image is not None else index
            self._cond.notify()
            return image

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify()
        self._thread.join(timeout=5)
        self.decoder.close()

    def _run(self) -> None:
        while True:
            with self._cond:
                while True:
                    if self._closed:
                        return
                    request, self._pending = self._pending, None
                    task = None if request is not None else self._next_task()
                    if request is not None or task is not None:
                        break
                    self._cond.wait()
            try:
                if request is not None:
                    image = self.decoder.frame(request)
                    self._keep_ready(request, image)
                    self._on_frame(request, image)
                elif task[0] == "ready":
                    self._keep_ready(task[1], self.decoder.frame(task[1]))
                else:
                    self.decoder.prefetch(task[1])
            except Exception:
                log.exception("Decoding failed (request %s, task %s)", request, task)
                with self._cond:
                    self._prefetch_enabled = False  # don't retry a broken frame in a loop

    def _keep_ready(self, index: int, image: np.ndarray) -> None:
        with self._cond:
            self._ready[index] = image
            # Drop images that playback has moved away from.
            keep = self.READY_AHEAD + 2
            for i in [i for i in self._ready if abs(i - self._position) > keep]:
                del self._ready[i]

    def _next_task(self) -> tuple[str, int] | None:
        """Next piece of work ahead of the playhead, or None. Called with the lock held."""
        if not self._prefetch_enabled:
            return None
        decoder, position, direction = self.decoder, self._position, self._direction
        last = len(decoder) - 1
        for k in range(1, self.READY_AHEAD + 1):
            i = position + k * direction
            if 0 <= i <= last and i not in self._ready:
                return ("ready", i)
        if direction > 0:
            end = min(position + self.PREFETCH_AHEAD, last)
            i = next((i for i in range(position + 1, end + 1) if not decoder.is_cached(i)), None)
            return ("decode", i) if i is not None else None
        # Moving backwards: decode the previous GOP from its keyframe, one frame per task,
        # so refilling the ready buffer can interleave with it.
        keyframe = self.info.keyframe_before(position)
        if keyframe == 0:
            return None
        previous = self.info.keyframe_before(keyframe - 1)
        i = next((i for i in range(previous, keyframe) if not decoder.is_cached(i)), None)
        return ("decode", i) if i is not None else None
