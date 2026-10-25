"""Snapshots and video export with overlays."""

import shutil

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from test_pose_ui import synthetic_track

from skianalys.core.annotations import Drawing
from skianalys.core.clipdata import ClipData, load_clip_data, save_clip_data
from skianalys.core.pose.processing import process
from skianalys.core.pose.track import save_track
from skianalys.core.video import probe
from skianalys.ui.export_video import ExportDialog, ExportOptions, export_video
from skianalys.ui.main_window import MainWindow
from skianalys.ui.render import FrameRenderer, qimage_to_bgra

RED = "#ff0000"


@pytest.fixture
def clip(tmp_path, cfr_video):
    video = shutil.copy(cfr_video, tmp_path / "Oslo 260908 SL Hugo A (4).mp4")
    # A thick red line across the frame, shown on every frame.
    line = Drawing("line", [(10, 48), (150, 48)], frame=0, color=RED, width=6)
    save_clip_data(video, ClipData(run=load_clip_data(video).run, drawings=[line]))
    save_track(video, synthetic_track())
    return video


def renderer_for(video, **kwargs):
    info = probe(video)
    data = load_clip_data(video)
    from skianalys.core.pose.track import load_track

    pose = process(load_track(video), info.average_fps)
    return FrameRenderer(info, data, pose, **kwargs)


def test_renderer_draws_overlays_and_caption(qapp, clip):
    plain = renderer_for(clip, drawings=False, skeleton=False, caption=False)
    full = renderer_for(clip, caption=False)  # on a 160x96 frame the caption covers the line
    frame = np.full((96, 160, 3), 128, np.uint8)
    a = qimage_to_bgra(plain.render(5, frame))
    b = qimage_to_bgra(full.render(5, frame))
    assert a.shape == (96, 160, 4)
    assert (a[48, 80, :3] == 128).all()
    assert b[48, 80, 2] > 200 and b[48, 80, 1] < 80  # the red line (BGRA: red is index 2)
    captioned = renderer_for(clip)
    assert (qimage_to_bgra(captioned.render(5, frame))[10, 10, :3] < 100).all()  # dark box
    caption = captioned.caption_lines(30)
    assert caption[0].startswith("Hugo A (4) · 2026-09-08 SL Oslo")
    assert caption[1].startswith("0:01.00")


def test_export_range_slow_motion_and_size(qapp, clip, tmp_path):
    out = tmp_path / "export.mp4"
    options = ExportOptions(out, start=10, end=29, repeat=2, height=0)
    assert export_video(clip, renderer_for(clip), options)
    info = probe(out)
    assert (info.width, info.height) == (160, 96)
    assert info.frame_count == 40  # 20 frames, each twice: half speed
    assert info.average_fps == pytest.approx(30, rel=0.02)


def test_cancelled_export_leaves_no_file(qapp, clip, tmp_path):
    out = tmp_path / "cancelled.mp4"
    options = ExportOptions(out, start=0, end=89, repeat=1, height=0)
    assert not export_video(
        clip, renderer_for(clip), options, progress=lambda done, total: done < 5
    )
    assert not out.exists()


def test_snapshot_and_clipboard(qtbot, tmp_path, clip):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.show()
    w.open_video(clip)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    image = w.snapshot()
    assert (image.width(), image.height()) == (160, 96)
    w.copy_snapshot()
    assert QApplication.clipboard().image().size() == image.size()
    ranges = w.export_ranges()
    assert ranges[0][1:] == (0, 89)
    w.playback.seek(10)
    w.playback.set_loop_in()
    w.playback.seek(20)
    w.playback.set_loop_out()
    assert w.export_ranges()[0][1:] == (10, 20)  # the loop region is offered first


def test_export_dialog_options(qtbot, clip, tmp_path):
    info = probe(clip)
    dialog = ExportDialog(info, tmp_path / "x.mp4", [("Whole clip", 0, 89)], has_pose=False)
    qtbot.addWidget(dialog)
    dialog.speed_box.setCurrentIndex(2)
    options = dialog.options()
    assert (options.start, options.end, options.repeat, options.height) == (0, 89, 4, 0)
    assert not options.skeleton  # no tracking: no skeleton to show


def test_icon_and_bundled_models(qapp, monkeypatch, tmp_path):
    from skianalys.core.pose import models
    from skianalys.ui.icon import app_icon, icon_image

    assert not icon_image(32).isNull()
    assert len(app_icon().availableSizes()) >= 5
    assert models.bundled_dir() is None  # running from source
    monkeypatch.setattr(models.sys, "_MEIPASS", str(tmp_path), raising=False)
    (tmp_path / "models").mkdir()
    bundled = tmp_path / "models" / models.POSE.filename
    bundled.write_bytes(b"onnx")
    assert models.find_model(models.POSE) == bundled  # the packaged copy comes first
