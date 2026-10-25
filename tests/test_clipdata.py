import json

import pytest

from skianalys.core.annotations import Drawing
from skianalys.core.clipdata import (
    ClipData,
    clips_with_data,
    load_clip_data,
    save_clip_data,
    sidecar_path,
    video_for_sidecar,
)
from skianalys.core.csvexport import format_number, write_csv
from skianalys.core.markers import Marker
from skianalys.core.runinfo import RunInfo


def test_json_round_trip():
    data = ClipData(
        run=RunInfo(athlete="Hugo A", date="2026-09-08", discipline="SL", place="Oslo"),
        drawings=[
            Drawing("vertical", [(1, 1), (2, 90)], frame=0),
            Drawing("text", [(1, 1)], frame=0, text="Knä över tår"),  # temporary: not saved
        ],
        markers=[Marker("gate", 50, 1.0, gate=5), Marker("edge", 60, 1.2)],
    )
    back = ClipData.from_json(data.to_json())
    assert back.run == data.run
    assert [d.to_dict() for d in back.drawings] == [data.drawings[0].to_dict()]
    assert [m.to_dict() for m in back.markers] == [m.to_dict() for m in data.markers]
    assert "Knä" not in data.to_json()  # telestrator drawings are never stored


def test_reads_version_1_files(tmp_path):
    video = tmp_path / "Oslo 260908 SL Ludvig (3).MP4"
    drawing = Drawing("line", [(0, 0), (5, 5)], frame=3)
    sidecar_path(video).write_text(
        json.dumps({"version": 1, "drawings": [drawing.to_dict()]}), encoding="utf-8"
    )
    data = load_clip_data(video)
    assert data.drawings == []  # old saved drawings are temporary now: ignored
    assert data.markers == []
    assert data.run.athlete == "Ludvig"  # guessed, as the old file had no run details


def test_newer_version_rejected():
    with pytest.raises(ValueError, match="newer"):
        ClipData.from_json(json.dumps({"version": 99}))


def test_save_and_load(tmp_path):
    video = tmp_path / "run.MP4"
    assert sidecar_path(video).name == "run.MP4.skianalys.json"
    assert video_for_sidecar(sidecar_path(video)) == video
    save_clip_data(video, load_clip_data(video))
    assert not sidecar_path(video).exists()  # nothing beyond filename guesses: no file

    data = load_clip_data(video)
    data.markers.append(Marker("start", 0, 0.0))
    save_clip_data(video, data)
    assert [m.kind for m in load_clip_data(video).markers] == ["start"]
    assert list(tmp_path.glob("*.tmp")) == []  # temp file replaced atomically

    data.markers.clear()  # removing everything is saved too
    save_clip_data(video, data)
    assert load_clip_data(video).markers == []


def test_edited_run_details_are_saved_without_markers(tmp_path):
    video = tmp_path / "clip.mp4"
    data = load_clip_data(video)
    data.run = RunInfo(athlete="Svante")
    save_clip_data(video, data)
    assert load_clip_data(video).run.athlete == "Svante"


def test_clips_with_data_skips_broken_files(tmp_path):
    good = tmp_path / "a.mp4"
    save_clip_data(good, ClipData(markers=[Marker("start", 0, 0.0)]))
    sidecar_path(tmp_path / "b.mp4").write_text("{ broken", encoding="utf-8")
    assert [video.name for video, _ in clips_with_data(tmp_path)] == ["a.mp4"]


def test_csv_for_swedish_excel(tmp_path):
    assert format_number(7.845, 2, ",") == "7,84" or format_number(7.845, 2, ",") == "7,85"
    assert format_number(None) == ""
    path = tmp_path / "t.csv"
    write_csv(path, ["Gate", "Tid"], [["Gate 5", 7.5], ["Mål", None]], decimal_point=",")
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM: Excel reads å/ä/ö correctly
    assert raw.decode("utf-8-sig").splitlines() == ["Gate;Tid", "Gate 5;7,50", "Mål;"]
    write_csv(path, ["a", "b"], [["x", 1.25]], decimal_point=".")
    assert path.read_text(encoding="utf-8-sig").splitlines() == ["a,b", "x,1.25"]
