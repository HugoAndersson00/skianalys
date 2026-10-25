"""Timing markers through the real window: hotkeys, panel, timeline and comparison."""

import shutil

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest

from skianalys.core.clipdata import load_clip_data
from skianalys.ui.compare_dialog import CompareDialog


@pytest.fixture
def folder(tmp_path, cfr_video):
    """Two runs of 'the same session' (copies of the 90-frame, 30 fps test clip)."""
    for name in ("Oslo 260908 SL Hugo A (4).mp4", "Oslo 260908 SL Ludvig (3).mp4"):
        shutil.copy(cfr_video, tmp_path / name)
    return tmp_path


@pytest.fixture
def window(qtbot, folder):
    from skianalys.ui.main_window import MainWindow

    w = MainWindow(QSettings(str(folder / "settings.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.resize(1100, 700)
    w.show()
    w.open_video(folder / "Oslo 260908 SL Hugo A (4).mp4")
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    yield w
    w.close()


def go_to(qtbot, window, frame):
    window.playback.seek(frame)
    qtbot.waitUntil(lambda: window.playback.shown_index == frame, timeout=3000)


def press(window, key):
    QTest.keyClick(window, key)


def markers(window):
    return window.document.data.markers


def test_run_details_guessed_from_filename(window):
    panel = window.timing_panel
    assert panel.athlete.text() == "Hugo A"
    assert panel.date.text() == "2026-09-08"
    assert panel.discipline.currentText() == "SL"
    assert panel.place.text() == "Oslo"


def test_gate_hotkeys_number_and_time(qtbot, window):
    for frame in (15, 45, 75):
        go_to(qtbot, window, frame)
        press(window, Qt.Key.Key_G)
    assert [(m.gate, m.frame) for m in markers(window)] == [(1, 15), (2, 45), (3, 75)]
    assert markers(window)[1].time == pytest.approx(1.5, abs=0.01)  # 30 fps
    assert window.timing_panel.table.rowCount() == 3
    assert window.timing_panel.table.item(2, 3).text() == "2.00"  # elapsed gate 1 -> 3
    assert "Gate 1 → Gate 3: 2.00 s" in window.timing_panel.summary.text()

    press(window, Qt.Key.Key_G)  # same frame again: refused
    assert len(markers(window)) == 3
    window.undo_group.undo()
    assert [m.gate for m in markers(window)] == [1, 2]


def test_renumber_and_jump(qtbot, window):
    for frame in (10, 20, 30):
        go_to(qtbot, window, frame)
        press(window, Qt.Key.Key_G)
    window.document.renumber_gates(markers(window)[1], 8)
    assert [m.gate for m in markers(window)] == [1, 8, 9]
    window.undo_group.undo()  # one step undoes the whole renumbering
    assert [m.gate for m in markers(window)] == [1, 2, 3]

    QTest.keySequence(window, QKeySequence("Ctrl+Left"))
    qtbot.waitUntil(lambda: window.playback.shown_index == 20, timeout=3000)
    QTest.keySequence(window, QKeySequence("Ctrl+Right"))
    qtbot.waitUntil(lambda: window.playback.shown_index == 30, timeout=3000)


def test_edges_start_finish_and_delete(qtbot, window):
    for frame, key in (
        (0, Qt.Key.Key_S),
        (20, Qt.Key.Key_E),
        (50, Qt.Key.Key_E),
        (80, Qt.Key.Key_F),
    ):
        go_to(qtbot, window, frame)
        press(window, key)
    assert [m.kind for m in markers(window)] == ["start", "edge", "edge", "finish"]
    assert "Turns: 1" in window.timing_panel.summary.text()

    go_to(qtbot, window, 50)
    QTest.keySequence(window, QKeySequence(QKeySequence.StandardKey.Delete))
    assert [m.kind for m in markers(window)] == ["start", "edge", "finish"]


def test_fit_moved_to_ctrl_0_and_f_marks_finish(qtbot, window):
    window.view.zoom_by(3)
    press(window, Qt.Key.Key_F)
    assert window.view.zoom == 3 and markers(window)[0].kind == "finish"
    QTest.keySequence(window, QKeySequence("Ctrl+0"))
    assert window.view.zoom == 1


def test_drag_marker_on_timeline(qtbot, window):
    go_to(qtbot, window, 30)
    press(window, Qt.Key.Key_G)
    timeline = window.timeline
    start = QPoint(round(timeline.x_of(30)), 10)
    end = QPoint(round(timeline.x_of(60)), 10)
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(timeline, end)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=end)
    assert markers(window)[0].frame == 60
    assert markers(window)[0].time == pytest.approx(2.0, abs=0.01)


def test_markers_saved_with_run_details(qtbot, window, folder):
    go_to(qtbot, window, 30)
    press(window, Qt.Key.Key_G)
    window.timing_panel.athlete.setText("Hugo Andersson")
    window.timing_panel.athlete.editingFinished.emit()
    window.close()
    data = load_clip_data(folder / "Oslo 260908 SL Hugo A (4).mp4")
    assert [m.gate for m in data.markers] == [1]
    assert data.run.athlete == "Hugo Andersson"


def test_compare_dialog(qtbot, window, folder):
    # Hugo: gates 3-5. Ludvig (other clip): gates 4-6, a bit faster from 4 to 5.
    for frame in (10, 40, 70):
        go_to(qtbot, window, frame)
        press(window, Qt.Key.Key_G)
    window.document.renumber_gates(markers(window)[0], 3)
    window.open_video(folder / "Oslo 260908 SL Ludvig (3).mp4")
    qtbot.waitUntil(lambda: window.playback.shown_index == 0, timeout=3000)
    for frame in (5, 30, 60):
        go_to(qtbot, window, frame)
        press(window, Qt.Key.Key_G)
    window.document.renumber_gates(markers(window)[0], 4)
    window.document.save()

    dialog = CompareDialog(folder, window.document.video_path, window)
    qtbot.addWidget(dialog)
    assert dialog.run_list.count() == 2  # both runs are in the same session
    c = dialog.comparison
    assert [c.label(i) for i in range(len(c.keys))] == ["Gate 4", "Gate 5"]
    assert dialog.table.horizontalHeaderItem(0).text() == "Ludvig (3)"  # fastest first
    assert dialog.table.item(2, 0).text().startswith("0.83")  # total, 25 frames at 30 fps
    assert "+0.17" in dialog.table.item(2, 1).text()  # Hugo: 30 frames, 0.17 s slower


def test_saved_markers_show_on_timeline_when_reopened(qtbot, window, folder):
    go_to(qtbot, window, 30)
    press(window, Qt.Key.Key_G)
    clip = window.document.video_path
    window.open_video(folder / "Oslo 260908 SL Ludvig (3).mp4")
    assert window.timeline._markers == []
    window.open_video(clip)
    assert [m.gate for m in window.timeline._markers] == [1]
