import json
import math

import pytest

from skianalys.core.annotations import (
    FADE_FRAMES,
    Annotations,
    Drawing,
    angle_degrees,
    distance_to,
    load_annotations,
    save_annotations,
    sidecar_path,
    snap_direction,
)


def test_angle_degrees():
    assert angle_degrees((10, 0), (0, 0), (0, 10)) == pytest.approx(90)
    assert angle_degrees((10, 0), (0, 0), (-10, 0)) == pytest.approx(180)
    assert angle_degrees((10, 0), (0, 0), (10, 10)) == pytest.approx(45)
    assert angle_degrees((0, 10), (0, 0), (10, 0)) == pytest.approx(90)  # order doesn't matter
    assert angle_degrees((0, 0), (0, 0), (5, 5)) == 0


def test_distance_to_shapes():
    line = Drawing("line", [(0, 0), (10, 0)], frame=0)
    assert distance_to(line, (5, 3)) == pytest.approx(3)
    assert distance_to(line, (13, 4)) == pytest.approx(5)  # beyond the end: to the endpoint
    circle = Drawing("circle", [(0, 0), (10, 0)], frame=0)
    assert distance_to(circle, (0, 12)) == pytest.approx(2)  # distance to the rim
    assert distance_to(circle, (0, 0)) == pytest.approx(10)
    angle = Drawing("angle", [(0, 10), (0, 0), (10, 0)], frame=0)
    assert distance_to(angle, (5, 1)) == pytest.approx(1)
    assert distance_to(Drawing("text", [(0, 0)], frame=0, text="x"), (0, 0)) == math.inf


def test_opacity_fades_outside_range():
    d = Drawing("line", [(0, 0), (1, 1)], frame=10, start=10, end=10)
    assert d.opacity_at(10) == 1
    assert 0 < d.opacity_at(11) < 1
    assert d.opacity_at(9) == d.opacity_at(11)
    assert d.opacity_at(10 + FADE_FRAMES + 1) == 0
    assert d.editable_at(10) and not d.editable_at(11)
    always = Drawing("line", [(0, 0), (1, 1)], frame=10)
    assert always.opacity_at(0) == always.opacity_at(10**6) == 1
    from_here = Drawing("line", [(0, 0), (1, 1)], frame=10, start=10)
    assert from_here.opacity_at(500) == 1 and from_here.opacity_at(5) < 1


def test_snap_direction_keeps_length():
    x, y = snap_direction((0, 0), (10, 1))
    assert (x, y) == pytest.approx((math.hypot(10, 1), 0))
    x, y = snap_direction((0, 0), (1, 10))  # near vertical
    assert x == pytest.approx(0, abs=1e-9) and y == pytest.approx(math.hypot(1, 10))


def test_json_round_trip():
    a = Annotations(
        [
            Drawing("angle", [(1, 2), (3, 4), (5, 6)], frame=7, start=7, end=9, color="#ffd60a"),
            Drawing("text", [(1, 1)], frame=0, text="Knee over toes", width=5),
        ]
    )
    b = Annotations.from_json(a.to_json())
    assert [d.to_dict() for d in b.drawings] == [d.to_dict() for d in a.drawings]


def test_unknown_kind_and_newer_version_rejected():
    with pytest.raises(ValueError):
        Drawing("hexagon", [], frame=0)
    with pytest.raises(ValueError, match="newer"):
        Annotations.from_json(json.dumps({"version": 99, "drawings": []}))


def test_save_and_load_sidecar(tmp_path):
    video = tmp_path / "run.MP4"
    assert sidecar_path(video).name == "run.MP4.skianalys.json"
    save_annotations(video, Annotations())
    assert not sidecar_path(video).exists()  # no file for a clip without drawings
    assert load_annotations(video).drawings == []

    drawing = Drawing("line", [(0, 0), (5, 5)], frame=3)
    save_annotations(video, Annotations([drawing]))
    assert [d.id for d in load_annotations(video).drawings] == [drawing.id]
    assert list(tmp_path.glob("*.tmp")) == []  # temp file replaced atomically

    save_annotations(video, Annotations())  # deleting every drawing is saved too
    assert load_annotations(video).drawings == []
