"""Checks against real footage in ./media (not in git). Skipped when no clips are present."""

import random
from pathlib import Path

import av
import numpy as np
import pytest

from skianalys.core.video import VideoDecoder

MEDIA = Path(__file__).parent.parent / "media"
CLIPS = sorted(MEDIA.glob("*.[mM][pP]4"), key=lambda p: p.stat().st_size) if MEDIA.exists() else []

pytestmark = pytest.mark.skipif(not CLIPS, reason="no clips in ./media")

N = 150  # frames compared per clip; enough to span several GOPs


def first_frames(path, n):
    with av.open(str(path)) as c:
        frames = []
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
            if len(frames) == n:
                return frames
    return frames


@pytest.mark.parametrize("clip", CLIPS[:2], ids=lambda p: p.name)
def test_random_access_matches_sequential(clip):
    expected = first_frames(clip, N)
    order = list(range(len(expected)))
    random.Random(2).shuffle(order)
    with VideoDecoder(clip, cache_size=8) as dec:
        for i in order[:40]:
            np.testing.assert_array_equal(dec.frame(i), expected[i], err_msg=f"frame {i}")
        for i in range(len(expected) - 1, len(expected) - 60, -1):  # stepping backwards
            np.testing.assert_array_equal(dec.frame(i), expected[i], err_msg=f"frame {i}")
