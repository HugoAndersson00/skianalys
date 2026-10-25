"""Frame-accurate random access to video frames by index."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np

from skianalys.core.video.clip import ClipInfo, probe


class VideoDecoder:
    """Decodes frames by index, with an LRU cache and a fast path for sequential reads.

    Random access seeks to the keyframe before the target and decodes forward until the
    frame whose PTS matches, so the result is identical to decoding from the start.
    Frames are returned as RGB ``uint8`` arrays of shape (height, width, 3), rotated upright.
    """

    def __init__(self, path: str | Path, cache_size: int = 64) -> None:
        self.info: ClipInfo = probe(path)
        self._container = av.open(str(self.info.path))
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        self._index_of_pts = {p: i for i, p in enumerate(self.info.pts)}
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._frames: Iterator[av.VideoFrame] | None = None
        self._last_index = -2  # index of the most recently decoded frame
        self._lock = threading.Lock()

    def __enter__(self) -> VideoDecoder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._container.close()

    def __len__(self) -> int:
        return self.info.frame_count

    def frame(self, index: int) -> np.ndarray:
        if not 0 <= index < self.info.frame_count:
            raise IndexError(f"Frame {index} out of range 0..{self.info.frame_count - 1}")
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache.move_to_end(index)
                return cached

            if index != self._last_index + 1 or self._frames is None:
                self._seek(index)
            image = self._decode_until(index)
            self._store(index, image)
            return image

    def _seek(self, index: int) -> None:
        self._container.seek(self.info.pts[index], stream=self._stream, backward=True)
        self._frames = self._container.decode(self._stream)
        self._last_index = -2

    def _decode_until(self, index: int) -> np.ndarray:
        target = self.info.pts[index]
        assert self._frames is not None
        for frame in self._frames:
            if frame.pts is None or frame.pts < target:
                # Frames between the keyframe and the target are cheap to keep around.
                i = self._index_of_pts.get(frame.pts) if frame.pts is not None else None
                if i is not None and i >= index - 8:
                    self._store(i, self._to_array(frame))
                continue
            self._last_index = self._index_of_pts.get(frame.pts, index)
            return self._to_array(frame)
        raise RuntimeError(f"Could not decode frame {index} (pts {target})")

    def _to_array(self, frame: av.VideoFrame) -> np.ndarray:
        image = frame.to_ndarray(format="rgb24")
        k = (self.info.rotation // 90) % 4
        if k:
            image = np.ascontiguousarray(np.rot90(image, k=k))
        return image

    def _store(self, index: int, image: np.ndarray) -> None:
        self._cache[index] = image
        self._cache.move_to_end(index)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
