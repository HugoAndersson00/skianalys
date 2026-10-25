import pytest
from PySide6.QtCore import QPoint, QSettings, Qt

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
