"""Follow cam: the camera path, the zoomed view that tracks the skier, and follow exports."""

import shutil

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from test_pose_ui import synthetic_track

from skianalys.core.pose.follow import follow_path, follow_rect, typical_height
from skianalys.core.pose.processing import Pose, process
from skianalys.core.pose.skeleton import K
from skianalys.core.pose.track import save_track
from skianalys.core.video import probe
from skianalys.ui.main_window import MainWindow

# --- the camera path ---------------------------------------------------------------------


def moving_pose(frames=60, jitter=0.0, missing=()):
    """A 100 px tall skier moving 5 px right per frame."""
    rng = np.random.default_rng(0)
    base = np.zeros((K, 2))
    base[:, 1] = np.linspace(-100, 0, K)  # head (nose) at -100 ... feet at 0
    kps = np.stack([base + (200 + 5 * t, 400) for t in range(frames)])
    kps += rng.normal(0, jitter, kps.shape)
    scores = np.full((frames, K), 0.9)
    for t in missing:
        kps[t] = np.nan
        scores[t] = 0
    return Pose(
        kps.astype(np.float32),
        scores.astype(np.float32),
        np.zeros(frames, bool),
        np.zeros(frames, bool),
    )


def test_path_follows_the_body_and_bridges_gaps():
    path = follow_path(moving_pose(missing=range(20, 30)), fps=50)
    assert path.shape == (60, 2)
    assert path[10, 0] == pytest.approx(250, abs=1)
    assert path[25, 0] == pytest.approx(325, abs=2)  # bridged through the gap
    assert not np.isnan(path).any()
    assert follow_path(moving_pose(missing=range(60)), fps=50) is None


def test_path_is_smoothed():
    jittery = follow_path(moving_pose(jitter=6), fps=50)
    steps = np.diff(jittery[5:-5, 0])
    assert steps.std() < 1.5  # raw jitter ±6 px; the camera glides at ~5 px per frame
    assert steps.mean() == pytest.approx(5, abs=0.3)


def test_typical_height_and_crop():
    assert typical_height(moving_pose()) == pytest.approx(100, abs=8)
    x, y, w, h = follow_rect(np.array([960, 540]), 220, (1920, 1080))
    assert (w / h) == pytest.approx(1920 / 1080) and h == 220
    assert (x + w / 2, y + h / 2) == pytest.approx((960, 540))
    x, y, w, h = follow_rect(np.array([5, 5]), 220, (1920, 1080))  # near a corner
    assert (x, y) == (0, 0)  # kept inside the frame
    assert follow_rect(np.array([0, 0]), 5000, (1920, 1080))[3] == 1080


# --- in the app --------------------------------------------------------------------------


@pytest.fixture
def window(qtbot, tmp_path, cfr_video):
    video = shutil.copy(cfr_video, tmp_path / "run.mp4")
    save_track(video, synthetic_track())  # skier moving right, 1 px per frame
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.resize(1000, 750)
    w.show()
    w.open_video(video)
    w.angle_dock.hide()  # a view tall enough that following never meets the frame edge
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    return w


def view_centre(w):
    view = w.view
    return view.mapToScene(view.viewport().rect().center())


def test_follow_cam_zooms_in_and_tracks_the_skier(qtbot, window):
    assert window.follow_action.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_C)
    assert window.follow_cam.on and window.view.zoom > 1
    path = window.follow_cam.path
    window.playback.seek(60)
    qtbot.waitUntil(lambda: window.playback.shown_index == 60, timeout=3000)
    centre = view_centre(window)
    assert centre.x() == pytest.approx(path[60][0], abs=3)

    window.view.zoom_by(1.5, around_mouse=True)  # wheel zoom while following
    assert view_centre(window).x() == pytest.approx(path[60][0], abs=3)


def test_panning_or_fitting_stops_following(window):
    window.follow_action.setChecked(True)
    window.view.panned.emit()
    assert (
        not window.follow_action.isChecked()
        and "you moved the view" in window.statusBar().currentMessage()
    )
    window.follow_action.setChecked(True)
    QTest.keySequence(window, "Ctrl+0")
    assert not window.follow_cam.on and window.view.zoom == 1


def test_no_follow_cam_without_tracking(qtbot, tmp_path, cfr_video):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.open_video(shutil.copy(cfr_video, tmp_path / "plain.mp4"))
    assert not w.follow_action.isEnabled()


def test_compare_window_follows_both(qtbot, tmp_path, cfr_video):
    from skianalys.ui.compare_window import CompareWindow

    a = shutil.copy(cfr_video, tmp_path / "a.mp4")
    b = shutil.copy(cfr_video, tmp_path / "b.mp4")
    for video in (a, b):
        save_track(video, synthetic_track())
    w = CompareWindow(a, b)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.playbacks[0].shown_index >= 0, timeout=3000)
    assert w.follow.isEnabled()
    w.follow.setChecked(True)
    assert all(cam.on for cam in w.follow_cams)
    assert all(pane.view.zoom > 1 for pane in w.panes)
    w.panes[1].view.panned.emit()
    assert not w.follow.isChecked()


def test_follow_export_crops_around_the_skier(qapp, tmp_path, cfr_video):
    from skianalys.core.clipdata import load_clip_data
    from skianalys.ui.export_video import ExportOptions, export_video
    from skianalys.ui.render import FrameRenderer

    video = shutil.copy(cfr_video, tmp_path / "run.mp4")
    track = synthetic_track()
    info = probe(video)
    renderer = FrameRenderer(info, load_clip_data(video), process(track, info.average_fps))
    out = tmp_path / "follow.mp4"
    assert export_video(video, renderer, ExportOptions(out, 0, 19, 1, 0, follow=True))
    result = probe(out)
    assert (result.width, result.height) == (160, 96) and result.frame_count == 20
