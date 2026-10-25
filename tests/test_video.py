import random

import av
import numpy as np
import pytest

from skianalys.core.video import VideoDecoder, probe


def sequential_frames(path) -> list[np.ndarray]:
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def test_probe_cfr(cfr_video):
    info = probe(cfr_video)
    assert info.frame_count == 90
    assert (info.width, info.height) == (160, 96)
    assert info.average_fps == pytest.approx(30, rel=0.01)
    assert not info.is_vfr


def test_probe_vfr_uses_real_timestamps(vfr_video, vfr_pts):
    info = probe(vfr_video)
    assert info.is_vfr
    assert info.frame_count == len(vfr_pts)
    for i in (0, 3, 6, 30, len(vfr_pts) - 1):
        assert info.time_of(i) == pytest.approx(vfr_pts[i] / 1000)


def test_index_at_inverts_time_of(vfr_video):
    info = probe(vfr_video)
    for i in range(info.frame_count):
        assert info.index_at(info.time_of(i)) == i
    assert info.index_at(-1.0) == 0
    assert info.index_at(1e6) == info.frame_count - 1


@pytest.mark.parametrize("video", ["cfr_video", "vfr_video"])
def test_random_seek_matches_sequential_decode(video, request):
    path = request.getfixturevalue(video)
    expected = sequential_frames(path)
    order = list(range(len(expected)))
    random.Random(1).shuffle(order)
    with VideoDecoder(path, cache_size=4) as dec:
        assert len(dec) == len(expected)
        for i in order:
            np.testing.assert_array_equal(dec.frame(i), expected[i], err_msg=f"frame {i}")


def test_sequential_and_backward_stepping(cfr_video):
    expected = sequential_frames(cfr_video)
    with VideoDecoder(cfr_video, cache_size=2) as dec:
        for i in [*range(20, 40), *range(39, 10, -1)]:
            np.testing.assert_array_equal(dec.frame(i), expected[i])


def test_out_of_range(cfr_video):
    with VideoDecoder(cfr_video) as dec, pytest.raises(IndexError):
        dec.frame(90)
