from PySide6.QtCore import Qt

from skianalys.ui.main_window import MainWindow


def test_open_and_step(qtbot, cfr_video):
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    window.open_video(cfr_video)
    assert window.index == 0
    assert window.slider.maximum() == 89

    window.step(1)
    assert window.index == 1
    window.step(-10)
    assert window.index == 0
    window.seek(1000)
    assert window.index == 89
    assert "frame 90 / 90" in window.position_label.text()


def test_playback_advances(qtbot, cfr_video):
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_video(cfr_video)
    qtbot.mouseClick(window.play_button, Qt.MouseButton.LeftButton)
    assert window.playing
    qtbot.waitUntil(lambda: window.index > 5, timeout=2000)
    window.pause()
    assert not window.playing
