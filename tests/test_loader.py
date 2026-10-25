import threading
import time

import av
import numpy as np

from skianalys.core.video import FrameLoader


class Collector:
    def __init__(self):
        self.frames: dict[int, np.ndarray] = {}
        self.order: list[int] = []
        self.event = threading.Event()

    def __call__(self, index, image):
        self.frames[index] = image
        self.order.append(index)
        self.event.set()

    def wait_for(self, index, timeout=3.0):
        deadline = time.monotonic() + timeout
        while index not in self.frames:
            assert time.monotonic() < deadline, f"frame {index} never arrived"
            self.event.wait(0.05)
            self.event.clear()


def wait_until(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_delivers_requested_frame(cfr_video):
    with av.open(str(cfr_video)) as c:
        expected = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    got = Collector()
    loader = FrameLoader(cfr_video, got)
    try:
        for i in (50, 3, 89):
            loader.request(i)
            got.wait_for(i)
            np.testing.assert_array_equal(got.frames[i], expected[i])
    finally:
        loader.close()


def test_only_newest_request_is_served(cfr_video):
    got = Collector()
    loader = FrameLoader(cfr_video, got)
    try:
        for i in range(0, 90, 3):  # a fast scrub
            loader.request(i)
        got.wait_for(87)
        assert got.order[-1] == 87
        assert len(got.order) < 30  # intermediate requests were dropped
    finally:
        loader.close()


def test_prefetches_ahead_when_moving_forward(cfr_video):
    loader = FrameLoader(cfr_video, Collector())
    try:
        loader.request(5)
        loader.request(6)
        wait_until(lambda: all(loader.decoder.is_cached(i) for i in range(7, 7 + 12)))
    finally:
        loader.close()


def test_prefetches_previous_gop_when_moving_backward(cfr_video):
    loader = FrameLoader(cfr_video, Collector())
    info = loader.info
    try:
        loader.request(60)
        loader.request(55)
        # The GOP before the one holding frame 55 should be decoded ahead of time.
        keyframe = info.keyframe_before(55)
        previous = info.keyframe_before(keyframe - 1)
        assert previous < keyframe
        wait_until(lambda: all(loader.decoder.is_cached(i) for i in range(previous, keyframe)))
    finally:
        loader.close()


def test_ready_frames_are_returned_immediately(cfr_video):
    got = Collector()
    loader = FrameLoader(cfr_video, got)
    try:
        assert loader.request(20) is None  # nothing is ready yet: delivered via callback
        got.wait_for(20)
        # Frames just ahead of the playhead get converted in the background.
        wait_until(lambda: loader.request(21) is not None)
        np.testing.assert_array_equal(loader.request(21), loader.decoder.frame(21))
    finally:
        loader.close()
