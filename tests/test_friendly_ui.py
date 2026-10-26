"""Start page, toolbar state, on-video messages, remembered layout and colour themes."""

import shutil

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from test_pose_ui import synthetic_track

from skianalys.core.clipdata import ClipData, save_clip_data
from skianalys.core.markers import Marker
from skianalys.core.pose.track import save_track
from skianalys.core.runinfo import RunInfo
from skianalys.ui import theme
from skianalys.ui.main_window import MainWindow
from skianalys.ui.welcome import describe


def make_window(qtbot, tmp_path):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.resize(1100, 750)
    with qtbot.waitExposed(w):
        w.show()
    return w


def open_clip(qtbot, w, video):
    w.open_video(video)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)


@pytest.fixture
def video(tmp_path, cfr_video):
    return shutil.copy(cfr_video, tmp_path / "Hugo SL 260908 (2).mp4")


def test_starts_on_the_start_page_and_opens_recent_videos(qtbot, tmp_path, video):
    w = make_window(qtbot, tmp_path)
    assert w.stack.currentWidget() is w.welcome
    assert not w.timing_dock.isVisible() and not w.drawing_toolbar.isVisible()
    assert not w.track_action.isEnabled() and not w.export_action.isEnabled()
    assert w.open_action.isEnabled()

    open_clip(qtbot, w, video)
    assert w.stack.currentWidget() is w.player_page
    assert w.timing_dock.isVisible() and w.drawing_toolbar.isVisible()
    assert w.track_action.isEnabled() and w.export_action.isEnabled()
    assert not w.skeleton_action.isEnabled()  # not tracked

    QTest.keyClick(w, Qt.Key.Key_W, Qt.KeyboardModifier.ControlModifier)  # close video
    assert w.playback is None and w.stack.currentWidget() is w.welcome
    assert not w.timing_dock.isVisible() and not w.export_action.isEnabled()
    recent = w.welcome.recent
    assert recent.count() == 1
    w.welcome.recent.itemClicked.emit(recent.item(0))  # click: open it again
    qtbot.waitUntil(lambda: w.playback is not None and w.playback.shown_index == 0)
    assert w.document.video_path == video


def test_recent_videos_say_what_they_contain(tmp_path, video):
    run = RunInfo(athlete="Hugo", discipline="SL", place="Oslo", date="2026-09-08")
    markers = [Marker("gate", 10, 0.3, gate=1), Marker("gate", 40, 1.3, gate=2)]
    save_clip_data(video, ClipData(run=run, markers=markers))
    save_track(video, synthetic_track())
    assert describe(video) == "Hugo · SL · Oslo · 2026-09-08 · 2 gates · tracked"
    assert describe(tmp_path / "gone.mp4") == "File not found"


def test_messages_on_the_video(qtbot, tmp_path, video):
    w = make_window(qtbot, tmp_path)
    open_clip(qtbot, w, video)
    QTest.keyClick(w, Qt.Key.Key_T)  # track: says what to do, on the video
    assert w.banner.isVisible() and "Click the skier" in w.banner.text()
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert not w.banner.isVisible()


def test_marker_buttons_mark_the_frame_on_screen(qtbot, tmp_path, video):
    from PySide6.QtWidgets import QPushButton

    w = make_window(qtbot, tmp_path)
    open_clip(qtbot, w, video)
    w.playback.seek(30)
    qtbot.waitUntil(lambda: w.playback.shown_index == 30)
    gate = next(b for b in w.timing_panel.findChildren(QPushButton) if b.text() == "Gate (G)")
    qtbot.mouseClick(gate, Qt.MouseButton.LeftButton)
    [marker] = w.document.data.markers
    assert (marker.kind, marker.frame) == ("gate", 30)
    assert w.banner.isVisible() and "Gate 1" in w.banner.text()


def test_layout_is_remembered(qtbot, tmp_path, video):
    w = make_window(qtbot, tmp_path)
    open_clip(qtbot, w, video)
    w.timing_dock.hide()
    w.close()
    again = make_window(qtbot, tmp_path)
    open_clip(qtbot, again, video)
    assert not again.timing_dock.isVisible()
    again.reset_layout()
    assert again.timing_dock.isVisible()


@pytest.fixture
def restore_theme():
    app = QApplication.instance()
    style, palette, sheet = app.style().name(), app.palette(), app.styleSheet()
    yield
    app.setStyleSheet(sheet)
    app.setStyle(style)
    app.setPalette(palette)
    theme._style = None  # (the application deleted it when the style was replaced)


def test_switching_theme_with_a_tracked_clip(qtbot, tmp_path, video, restore_theme):
    save_track(video, synthetic_track())
    theme.apply_theme(True)
    w = make_window(qtbot, tmp_path)
    open_clip(qtbot, w, video)
    assert w.angle_dock.isVisible() and theme.is_dark()
    w.dark_action.setChecked(False)  # this crashed once: the graphs rebuilt mid-change
    qtbot.wait(50)
    assert not theme.is_dark() and not w.angle_panel.dark
    assert w.settings.value("theme") == "light"
    w.dark_action.setChecked(True)
    qtbot.wait(50)
    assert theme.is_dark() and w.angle_panel.dark and w.angle_panel.plots
