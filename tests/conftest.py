from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

WIDTH, HEIGHT = 160, 96


def _pattern(i: int) -> np.ndarray:
    """A frame whose content depends on its index, so frames can be told apart."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img[..., 0] = (i * 7) % 256
    img[:, : (i * 3) % WIDTH, 1] = 255
    return img


def write_video(
    path: Path, pts_ms: list[int], gop: int = 10, metadata: dict | None = None,
) -> Path:
    with av.open(str(path), "w") as container:
        container.metadata.update(metadata or {})
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.gop_size = gop
        for i, t in enumerate(pts_ms):
            frame = av.VideoFrame.from_ndarray(_pattern(i), format="rgb24")
            frame.pts = t
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


@pytest.fixture(scope="session")
def cfr_video(tmp_path_factory) -> Path:
    """90 frames at a constant 30 fps."""
    path = tmp_path_factory.mktemp("video") / "cfr.mp4"
    return write_video(path, [round(i * 1000 / 30) for i in range(90)])


@pytest.fixture(scope="session")
def vfr_pts() -> list[int]:
    """Irregular frame intervals, like a phone dropping frames."""
    deltas = [33, 33, 50, 17, 33, 100, 33, 33, 20, 46] * 6
    return [sum(deltas[:i]) for i in range(len(deltas) + 1)]


@pytest.fixture(scope="session")
def vfr_video(tmp_path_factory, vfr_pts) -> Path:
    path = tmp_path_factory.mktemp("video") / "vfr.mp4"
    return write_video(path, vfr_pts)
