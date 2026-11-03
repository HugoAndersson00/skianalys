import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest

from skianalys.ui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings)
    qtbot.addWidget(w)
    w.show()
    yield w
    w.close()


def wait_shown(qtbot, window, index):
    qtbot.waitUntil(lambda: window.playback.shown_index == index, timeout=3000)


def test_fullscreen_shows_only_the_video_and_keeps_the_keys(qtbot, window, cfr_video):
    window.open_video(cfr_video)
    wait_shown(qtbot, window, 0)
    window.activateWindow()  # shortcuts only reach the active window
    qtbot.waitUntil(window.isActiveWindow, timeout=3000)
    assert window.timing_dock.isVisible()

    QTest.keyClick(window, Qt.Key.Key_F11)
    assert window.isFullScreen()
    for bar in (window.menuBar(), window.main_toolbar, window.drawing_toolbar,
                window.statusBar(), window.timing_dock):  # fmt: skip
        assert not bar.isVisible()
    assert window.timeline.isVisible() and window.fullscreen_button.isVisible()

    # Keys from the hidden menus and the hidden tool strip still work.
    QTest.keyClick(window, Qt.Key.Key_Right)
    wait_shown(qtbot, window, 1)
    QTest.keyClick(window, Qt.Key.Key_2)
    assert window.layer.tool == "line"

    # Esc: first back to Select, as ever, then out of fullscreen.
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert window.layer.tool == "select" and window.isFullScreen()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not window.isFullScreen()
    for bar in (window.menuBar(), window.main_toolbar, window.drawing_toolbar,
                window.statusBar(), window.timing_dock):  # fmt: skip
        assert bar.isVisible()

    # The tool strip's keys belong to the strip again: off with it, as before.
    assert window.drawing_toolbar.tool_actions["line"] not in window.actions()


def test_fullscreen_needs_a_video_and_ends_with_it(qtbot, window, cfr_video):
    assert not window.fullscreen_action.isEnabled()
    window.open_video(cfr_video)
    assert window.fullscreen_action.isEnabled()

    window.fullscreen_action.setChecked(True)
    window.open_compare(cfr_video, None)
    assert not window.isFullScreen() and not window.fullscreen_action.isEnabled()
    assert not window.menuBar().isHidden()
    window.close_compare()
    assert window.timing_dock.isVisible()

    window.fullscreen_action.setChecked(True)
    window.close_video()
    assert not window.isFullScreen() and not window.fullscreen_action.isChecked()
    assert not window.statusBar().isHidden()


def test_fullscreen_is_not_remembered(qtbot, tmp_path, cfr_video):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings)
    qtbot.addWidget(w)
    w.show()
    w.open_video(cfr_video)
    w.fullscreen_action.setChecked(True)
    w.close()

    again = MainWindow(settings)
    qtbot.addWidget(again)
    again.show()
    assert not again.isFullScreen()
    again.open_video(cfr_video)
    assert again.timing_dock.isVisible()
    again.close()


def test_open_and_step(qtbot, window, cfr_video):
    window.open_video(cfr_video)
    wait_shown(qtbot, window, 0)

    window.playback.step(1)
    wait_shown(qtbot, window, 1)
    window.playback.step(-10)
    wait_shown(qtbot, window, 0)
    window.playback.seek(1000)
    wait_shown(qtbot, window, 89)
    assert "frame 90 / 90" in window.position_label.text()
    assert window.timeline.position == 89


def test_play_button_and_speed_box(qtbot, window, cfr_video):
    window.open_video(cfr_video)
    window.speed_box.setCurrentIndex(window.speed_box.findData(2.0))
    assert window.playback.speed == 2.0
    qtbot.mouseClick(window.play_button, Qt.MouseButton.LeftButton)
    assert window.playback.playing
    assert window.play_button.text() == "Pause"
    qtbot.waitUntil(lambda: window.playback.shown_index > 10, timeout=3000)
    qtbot.mouseClick(window.play_button, Qt.MouseButton.LeftButton)
    assert not window.playback.playing


def test_timeline_click_seeks(qtbot, window, cfr_video):
    window.open_video(cfr_video)
    timeline = window.timeline
    qtbot.mouseClick(timeline, Qt.MouseButton.LeftButton, pos=QPoint(round(timeline.x_of(45)), 10))
    wait_shown(qtbot, window, 45)


def test_recent_files_remembered(window, cfr_video, vfr_video):
    window.open_video(cfr_video)
    window.open_video(vfr_video)
    window.open_video(cfr_video)
    assert window.recent_files() == [str(cfr_video), str(vfr_video)]


def test_zoom_and_fit(qtbot, window, cfr_video):
    window.open_video(cfr_video)
    wait_shown(qtbot, window, 0)
    window.view.zoom_by(2)
    assert window.view.zoom == 2
    window.view.zoom_by(100)
    assert window.view.zoom == 16
    window.view.fit()
    assert window.view.zoom == 1
    window.view.zoom_by(0.5)  # can't zoom out past fit
    assert window.view.zoom == 1
