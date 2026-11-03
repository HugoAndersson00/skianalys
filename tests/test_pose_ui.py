"""Tracking in the app: picking the skier, the skeleton overlay and the angle graphs."""

import shutil

import numpy as np
import pytest
from PySide6.QtCore import QObject, QPointF, QSettings, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from skianalys.core.pose.skeleton import K
from skianalys.core.pose.track import DETECTED, PoseTrack, pose_path, save_track
from skianalys.ui import main_window as main_window_module
from skianalys.ui.main_window import MainWindow


def synthetic_track(frames=90):
    """A small figure in the 160x96 test frame, moving right."""
    base = np.array(
        [(0, -30), (-2, -31), (2, -31), (-3, -30), (3, -30), (-6, -22), (6, -22), (-8, -12),
         (8, -12), (-9, -4), (9, -4), (-4, 0), (4, 0), (-5, 12), (5, 12), (-5, 25), (5, 25)],
        np.float32,
    )  # fmt: skip
    kps = np.stack([base + (40 + i, 60) for i in range(frames)])
    return PoseTrack(
        kps,
        np.full((frames, K), 0.9, np.float32),
        np.zeros((frames, 4), np.float32),
        np.full(frames, DETECTED, np.uint8),
        {"start": 0, "seconds": 1.0},
    )


@pytest.fixture
def clip(tmp_path, cfr_video):
    return shutil.copy(cfr_video, tmp_path / "run.mp4")


def make_window(qtbot, tmp_path, clip):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.resize(1000, 750)
    w.show()
    w.open_video(clip)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    return w


def test_untracked_clip_shows_hint(qtbot, tmp_path, clip):
    w = make_window(qtbot, tmp_path, clip)
    assert w.pose is None and not w.angle_dock.isVisible()
    assert "Track skier" in w.angle_panel.readout.text()
    assert not w.delete_pose_action.isEnabled()


def test_saved_tracking_is_shown(qtbot, tmp_path, clip):
    save_track(clip, synthetic_track())
    w = make_window(qtbot, tmp_path, clip)
    assert w.pose is not None and w.angle_dock.isVisible()
    item = w.pose_overlay.item
    assert item.isVisible() and item.keypoints[0][0] == pytest.approx(40, abs=0.5)

    w.playback.seek(30)
    qtbot.waitUntil(lambda: w.playback.shown_index == 30, timeout=3000)
    assert item.keypoints[0][0] == pytest.approx(70, abs=0.5)
    assert "Left hip</span> <b>" in w.angle_panel.readout.text()
    # The graphs follow at most every 80 ms during playback: wait for them to catch up.
    qtbot.waitUntil(lambda: abs((w.angle_panel.playhead.time or 0) - 1.0) < 0.02, timeout=1000)

    QTest.keyClick(w, Qt.Key.Key_B)  # hide the skeleton
    assert not item.isVisible()
    QTest.keyClick(w, Qt.Key.Key_B)
    assert item.isVisible()


class FakeJob(QObject):
    """Stands in for PoseJob: 'tracks' instantly when started."""

    progress = Signal(str, int, int)
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()
    started_with = None

    def __init__(self, video, start, target, parent=None):
        super().__init__(parent)
        self.video = video
        FakeJob.started_with = (start, target)

    def start(self):
        track = synthetic_track()
        save_track(self.video, track)
        self.succeeded.emit(track)
        self.finished.emit()

    def cancel(self):
        pass


def test_tracked_in_fullscreen_shows_the_angles_after_it(qtbot, tmp_path, clip):
    w = make_window(qtbot, tmp_path, clip)
    w.fullscreen_button.click()
    assert w.isFullScreen()
    w._set_pose(synthetic_track())
    assert w.pose is not None and not w.angle_dock.isVisible()  # the video keeps the screen
    w.fullscreen_button.click()
    assert not w.isFullScreen() and w.angle_dock.isVisible()


def test_pick_the_skier_then_track(qtbot, tmp_path, clip, monkeypatch):
    monkeypatch.setattr(main_window_module, "PoseJob", FakeJob)
    w = make_window(qtbot, tmp_path, clip)
    w.playback.seek(12)
    qtbot.waitUntil(lambda: w.playback.shown_index == 12, timeout=3000)
    QTest.keyClick(w, Qt.Key.Key_T)
    assert w.view.input_handler is w._picking
    pos = w.view.mapFromScene(QPointF(50, 60))
    QTest.mouseClick(w.view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    start, (x, y) = FakeJob.started_with
    assert start == 12 and x == pytest.approx(50, abs=1) and y == pytest.approx(60, abs=1)
    assert w.view.input_handler is w.layer  # back to drawing
    assert w.pose is not None and pose_path(clip).exists()
    assert "Tracked the skier in 100%" in w.statusBar().currentMessage()


def test_escape_cancels_picking(qtbot, tmp_path, clip):
    w = make_window(qtbot, tmp_path, clip)
    w.start_tracking()
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert w._picking is None and w.view.input_handler is w.layer


def test_delete_tracking(qtbot, tmp_path, clip, monkeypatch):
    save_track(clip, synthetic_track())
    w = make_window(qtbot, tmp_path, clip)
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
    )
    w.delete_tracking()
    assert w.pose is None and not pose_path(clip).exists()
    assert not w.pose_overlay.item.isVisible()


def test_failed_tracking_is_reported(qtbot, tmp_path, clip, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: shown.append(a[2])))
    w = make_window(qtbot, tmp_path, clip)
    w._on_pose_failed("No person found where you clicked.")
    assert shown == ["No person found where you clicked."]
    w._on_pose_failed("")  # cancelled: just a status message
    assert w.statusBar().currentMessage() == "Tracking cancelled"


def test_compare_window_shows_skeletons(qtbot, tmp_path, cfr_video):
    from skianalys.ui.compare_view import CompareView

    a = shutil.copy(cfr_video, tmp_path / "a.mp4")
    b = shutil.copy(cfr_video, tmp_path / "b.mp4")
    save_track(a, synthetic_track())
    w = CompareView(a, b)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.playbacks[0].shown_index >= 0, timeout=3000)
    assert w.skeletons[0].pose is not None and w.skeletons[1].pose is None
    assert w.skeletons[0].item.isVisible()
    w.show_skeletons.setChecked(False)
    assert not w.skeletons[0].item.isVisible()


def test_skeleton_gets_finer_for_a_small_skier():
    from PySide6.QtCore import QPointF

    from skianalys.ui.pose_view import MIN_SCALE, skeleton_scale

    def body(height):
        return [QPointF(100, 100), QPointF(110, 100 + height)]

    assert skeleton_scale(body(400)) == 1.0  # close-up or zoomed in: full size
    assert skeleton_scale(body(100)) == pytest.approx(0.5)
    assert skeleton_scale(body(20)) == MIN_SCALE  # never thinner than this
