"""The ski path: compensating camera motion, trail and whole-run views, storage, and UI."""

import shutil

import numpy as np
import pytest
from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtTest import QTest
from test_pose_ui import synthetic_track

from skianalys.core.pose.processing import Pose, smooth_points
from skianalys.core.pose.skeleton import L_ANKLE, R_ANKLE, K
from skianalys.core.pose.ski_path import TRAIL_SECONDS, ski_path
from skianalys.core.pose.track import load_track, save_track
from skianalys.core.video.motion import apply_homography, translation
from skianalys.ui import main_window as main_window_module
from skianalys.ui.main_window import MainWindow

FPS = 50


def zoom_pan(t):
    """Frame t's pixels -> frame 0's: the view pans right and zooms in a little."""
    zoom = 1.002**t
    return translation(6 * t, 2 * t) @ np.diag([1 / zoom, 1 / zoom, 1.0])


def skier_pose(frames=150):
    """Skis carving an S on the snow (frame-0 coordinates), seen by the moving camera."""
    t = np.arange(frames)
    world = np.stack([800 + 200 * np.sin(t / 20), 300 + 3 * t], axis=1)
    kps = np.full((frames, K, 2), np.nan)
    for i in range(frames):
        feet = apply_homography(np.linalg.inv(zoom_pan(i)), world[i : i + 1])[0]
        kps[i, L_ANKLE] = feet - (6, 0)
        kps[i, R_ANKLE] = feet + (6, 0)
    scores = np.zeros((frames, K))
    scores[:, [L_ANKLE, R_ANKLE]] = 0.9
    pose = Pose(
        kps.astype(np.float32),
        scores.astype(np.float32),
        np.zeros(frames, bool),
        np.zeros(frames, bool),
    )
    return pose, world, np.array([zoom_pan(i) for i in range(frames)])


def test_path_is_fixed_on_the_snow_despite_pan_and_zoom():
    pose, world, homographies = skier_pose()
    path = ski_path(pose, homographies, np.ones(len(world), bool), FPS)
    # Light smoothing only: it rounds this tight S by about a pixel (more on screen once the
    # camera has zoomed in).
    assert np.abs(path.world[5:-5] - world[5:-5]).max() < 1.5
    # Drawn on frame 100, the skis' current point sits on the skis in that frame.
    on_screen = path.on_screen(100)
    feet = pose.keypoints[100, [L_ANKLE, R_ANKLE]].mean(axis=0)
    assert np.abs(on_screen[100] - feet).max() < 2.0


def test_trail_and_whole_run():
    pose, world, homographies = skier_pose()
    path = ski_path(pose, homographies, np.ones(len(world), bool), FPS)
    points, opacity, valid = path.visible(120, "trail")
    assert len(points) == TRAIL_SECONDS * FPS + 1 and valid.all()
    assert opacity[0] < 0.2 and opacity[-1] == 1 and (np.diff(opacity) > 0).all()
    points, opacity, valid = path.visible(120, "whole")
    assert len(points) == len(world)
    assert (opacity[:121] == 1).all() and (opacity[121:] < 0.5).all()  # the future is faint
    assert path.visible(10_000, "trail")[0].shape == (0, 2)


def test_gaps_where_skis_or_camera_are_unknown():
    pose, world, homographies = skier_pose()
    pose.scores[40:45, L_ANKLE] = 0.1  # ankle not found
    reliable = np.ones(len(world), bool)
    reliable[80:83] = False  # camera motion guessed
    path = ski_path(pose, homographies, reliable, FPS)
    assert not path.valid[40:45].any() and not path.valid[80:83].any()
    assert path.valid[50:75].all()


def test_old_offsets_still_work():
    pose, world, _ = skier_pose(30)
    offsets = np.zeros((30, 2))  # a still camera, stored as plain offsets
    path = ski_path(pose, offsets, np.ones(30, bool), FPS)
    assert path.homographies.shape == (30, 3, 3)


def test_smooth_points_respects_weights():
    points = np.stack([np.arange(40.0), np.zeros(40)], axis=1)
    points[20] = (500, 500)  # a wild point with no weight
    weights = np.ones(40)
    weights[20] = 0
    out = smooth_points(points, sigma=2, weights=weights)
    assert out[20, 1] == pytest.approx(0, abs=1e-9) and out[10, 0] == pytest.approx(10)


def test_camera_motion_is_saved_with_the_tracking(tmp_path):
    track = synthetic_track()
    track.camera = np.tile(np.eye(3), (len(track), 1, 1))
    track.camera_quality = np.full(len(track), 100.0)
    save_track(tmp_path / "run.mp4", track)
    back = load_track(tmp_path / "run.mp4")
    assert back.camera.shape == (len(track), 3, 3) and back.camera_quality[0] == 100


# --- in the app --------------------------------------------------------------------------


def tracked(video, with_camera=True):
    track = synthetic_track()
    if with_camera:
        track.camera = np.tile(np.eye(3), (len(track), 1, 1))
        track.camera_quality = np.full(len(track), 100.0)
    save_track(video, track)
    return track


@pytest.fixture
def window(qtbot, tmp_path, cfr_video):
    def open_(with_camera=True):
        video = shutil.copy(cfr_video, tmp_path / "run.mp4")
        tracked(video, with_camera)
        w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
        qtbot.addWidget(w)
        with qtbot.waitExposed(w):
            w.show()
        w.activateWindow()
        qtbot.waitUntil(w.isActiveWindow, timeout=3000)
        w.open_video(video)
        qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
        return w

    return open_


def test_r_shows_the_path_in_both_styles(qtbot, window):
    w = window()
    assert w.ski_action.isEnabled() and not w.ski_overlay.item.isVisible()
    QTest.keyClick(w, Qt.Key.Key_R)
    w.playback.seek(80)
    qtbot.waitUntil(lambda: w.playback.shown_index == 80, timeout=3000)
    item = w.ski_overlay.item
    assert item.isVisible() and len(item.points) == TRAIL_SECONDS * 30 + 1  # test clip: 30 fps
    w.ski_mode_actions["whole"].trigger()
    assert len(item.points) == 90 and w.settings.value("ski_path/mode") == "whole"
    image = w.snapshot()  # the snapshot shows it too
    assert image is not None
    QTest.keyClick(w, Qt.Key.Key_R)
    assert not item.isVisible()


class FakeCameraJob(QObject):
    progress = Signal(str, int, int)
    succeeded = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, video, track, parent=None):
        super().__init__(parent)
        self.video, self.track = video, track

    def start(self):
        self.track.camera = np.tile(np.eye(3), (len(self.track), 1, 1))
        self.track.camera_quality = np.full(len(self.track), 100.0)
        save_track(self.video, self.track)
        self.succeeded.emit(self.track)
        self.finished.emit()

    def cancel(self):
        pass


def test_older_tracking_measures_camera_motion_first(qtbot, window, monkeypatch):
    monkeypatch.setattr(main_window_module, "CameraJob", FakeCameraJob)
    w = window(with_camera=False)
    assert w.ski_overlay.path is None
    w.ski_action.setChecked(True)
    assert w.ski_overlay.path is not None and w.ski_overlay.item.isVisible()
    assert "ski path is ready" in w.statusBar().currentMessage()


def test_export_dialog_offers_the_path(qtbot, window, tmp_path):
    from skianalys.ui.export_video import ExportDialog

    w = window()
    w.ski_action.setChecked(True)
    dialog = ExportDialog(
        w.playback.info,
        tmp_path / "x.mp4",
        w.export_ranges(),
        True,
        has_ski_path=True,
        ski_path_on=True,
    )
    qtbot.addWidget(dialog)
    assert dialog.options().ski_path


def test_compare_window_shows_both_paths(qtbot, tmp_path, cfr_video):
    from skianalys.ui.compare_window import CompareWindow

    a = shutil.copy(cfr_video, tmp_path / "a.mp4")
    b = shutil.copy(cfr_video, tmp_path / "b.mp4")
    tracked(a)
    tracked(b, with_camera=False)
    w = CompareWindow(a, b)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.playbacks[0].shown_index >= 0, timeout=3000)
    assert w.show_ski_paths.isEnabled()
    w.show_ski_paths.setChecked(True)
    assert w.ski_paths[0].item.isVisible()
    assert w.ski_paths[1].path is None  # tracked before camera motion: no path
