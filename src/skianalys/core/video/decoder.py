"""Frame-accurate random access to video frames by index."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np

from skianalys.core.video.clip import ClipInfo, probe

DEFAULT_CACHE_BYTES = 512 * 2**20


class VideoDecoder:
    """Decodes frames by index, with an LRU cache of decoded frames.

    A request decodes forward from the current position when the target's keyframe has
    already been passed, and otherwise seeks to that keyframe. Every frame decoded on the
    way is cached (as compact YUV, converted to RGB on access), so stepping backwards
    through a group of pictures is free after the first frame.

    Calls are serialized by a lock; in the app a single FrameLoader thread drives it.
    Frames are returned as ``uint8`` arrays of shape (height, width, channels), rotated
    upright, in ``pixel_format`` (RGB by default).
    """

    def __init__(
        self,
        path: str | Path,
        cache_size: int | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
        pixel_format: str = "rgb24",
    ) -> None:
        self.info: ClipInfo = probe(path)
        self.pixel_format = pixel_format  # e.g. "bgra" for Qt's native 32-bit layout
        self._container = av.open(str(self.info.path))
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        self._index_of_pts = {p: i for i, p in enumerate(self.info.pts)}
        self._cache: OrderedDict[int, av.VideoFrame] = OrderedDict()
        if cache_size is None:
            approx_frame_bytes = self.info.width * self.info.height * 2  # ~YUV 4:2:0/4:2:2
            cache_size = max(32, cache_bytes // approx_frame_bytes)
        self.cache_size = cache_size
        self._frames: Iterator[av.VideoFrame] | None = None
        self._last_index = -1  # most recently decoded frame; -1 right after a seek
        self._valid_from = 0  # keyframe of the last seek; earlier frames may be corrupt
        self._lock = threading.Lock()

    def __enter__(self) -> VideoDecoder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            self._container.close()

    def __len__(self) -> int:
        return self.info.frame_count

    def is_cached(self, index: int) -> bool:
        return index in self._cache

    def frame(self, index: int) -> np.ndarray:
        with self._lock:
            return self._to_array(self._decoded(index))

    def prefetch(self, index: int) -> None:
        """Decode ``index`` into the cache without converting it to an image."""
        with self._lock:
            self._decoded(index)

    def _decoded(self, index: int) -> av.VideoFrame:
        if not 0 <= index < self.info.frame_count:
            raise IndexError(f"Frame {index} out of range 0..{self.info.frame_count - 1}")
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        keyframe = self.info.keyframe_before(index)
        if self._frames is None or not keyframe <= self._last_index < index:
            self._seek(keyframe)
        return self._decode_until(index)

    def _seek(self, keyframe: int) -> None:
        self._container.seek(self.info.pts[keyframe], stream=self._stream, backward=True)
        self._frames = self._container.decode(self._stream)
        self._last_index = -1
        self._valid_from = keyframe

    def _decode_until(self, index: int) -> av.VideoFrame:
        target = self.info.pts[index]
        assert self._frames is not None
        for frame in self._frames:
            i = self._index_of_pts.get(frame.pts) if frame.pts is not None else None
            if i is None or i < self._valid_from:
                # Leading frames of an open GOP reference the previous GOP: don't trust them.
                continue
            self._store(i, frame)
            self._last_index = i
            if frame.pts >= target:
                if i != index:
                    self._store(index, frame)  # target frame missing from the stream
                return frame
        raise RuntimeError(f"Could not decode frame {index} (pts {target})")

    def _to_array(self, frame: av.VideoFrame) -> np.ndarray:
        image = frame.to_ndarray(format=self.pixel_format)
        k = (self.info.rotation // 90) % 4
        if k:
            image = np.ascontiguousarray(np.rot90(image, k=k))
        return image

    def _store(self, index: int, frame: av.VideoFrame) -> None:
        self._cache[index] = frame
        self._cache.move_to_end(index)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
