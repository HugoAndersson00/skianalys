"""Side-by-side comparison of two runs on one clock."""

import shutil

import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtTest import QTest

from skianalys.core.clipdata import ClipData, save_clip_data
from skianalys.core.markers import Marker
from skianalys.core.timing import sync_points
from skianalys.ui.compare_view import CTRL, LAYOUTS, CompareView

# Test clips: 90 frames at 30 fps (0..2.967 s), 160x96.


def gate(n, frame):
    return Marker("gate", frame, frame / 30, gate=n)


@pytest.fixture
def clips(tmp_path, cfr_video):
    """Run A passes gate 3 at frame 30 and gate 4 at 60; run B at frames 45 and 70."""
    a = shutil.copy(cfr_video, tmp_path / "Oslo 260908 SL Hugo A (4).mp4")
    b = shutil.copy(cfr_video, tmp_path / "Oslo 260908 SL Ludvig (3).mp4")
    save_clip_data(a, ClipData(markers=[gate(3, 30), gate(4, 60)]))
    save_clip_data(b, ClipData(markers=[gate(3, 45), gate(4, 70)]))
    return a, b


@pytest.fixture
def window(qtbot, clips):
    w = CompareView(*clips)
    qtbot.addWidget(w)
    w.show()
    return w  # qtbot closes it (and the window deletes itself on close)


def shown(window):
    return tuple(p.shown_index for p in window.playbacks)


def wait_shown(qtbot, window, a, b):
    try:
        qtbot.waitUntil(lambda: shown(window) == (a, b), timeout=3000)
    except Exception:
        pair = window.pair
        idx = tuple(p.index for p in window.playbacks)
        raise AssertionError(
            f"shown {shown(window)} requested {idx} t={pair.t} want {(a, b)}"
        ) from None


def test_sync_points():
    points = sync_points([gate(3, 30), gate(4, 60), gate(5, 80)], [gate(4, 70), gate(5, 85)])
    assert [p[0] for p in points] == ["Gate 4", "Gate 5", "Clip start"]
    assert points[0][1:] == pytest.approx((2.0, 70 / 30))


def test_opens_synced_at_first_common_gate(qtbot, window):
    assert window.sync_box.currentText() == "Gate 3"
    assert [window.sync_box.itemText(i) for i in range(window.sync_box.count())] == [
        "Gate 3",
        "Gate 4",
        "Clip start",
    ]
    wait_shown(qtbot, window, 30, 45)
    assert "Hugo A (4)" in window.panes[0].header.text()
    assert "Ludvig (3)" in window.panes[1].header.text()
    assert window.position_label.text() == "+0.00 s from Gate 3"


def test_step_moves_both(qtbot, window):
    window.pair.step(10)
    wait_shown(qtbot, window, 40, 55)
    window.pair.step(-25)
    wait_shown(qtbot, window, 15, 30)


def test_other_sync_points_and_nudge(qtbot, window):
    window.sync_box.setCurrentIndex(1)  # Gate 4
    wait_shown(qtbot, window, 60, 70)
    window.pair.nudge_b(2)
    wait_shown(qtbot, window, 60, 72)
    assert "+2 fr" in window.nudge_label.text()
    window.sync_box.setCurrentIndex(2)  # Clip start: nudge resets
    wait_shown(qtbot, window, 0, 0)


def test_outside_a_clip_holds_its_end_frame(qtbot, window):
    window.pair.seek_time(window.pair.t_min)  # 1.5 s before gate 3: before A starts
    wait_shown(qtbot, window, 0, 0)
    assert not window.pair.in_clip(0) and window.pair.in_clip(1)
    assert "outside this clip" in window.panes[0].header.text()


def test_playback_keeps_runs_in_step(qtbot, window):
    window.pair.set_speed(2.0)
    pairs = []
    window.pair.position_changed.connect(
        lambda _: pairs.append(tuple(p.index for p in window.playbacks))
    )
    window.pair.play()
    qtbot.waitUntil(lambda: not window.pair.playing, timeout=5000)
    assert window.pair.t == pytest.approx(window.pair.t_max)
    # B passes gate 3 15 frames later than A: while both clips run, B is 15 frames on.
    running = [(a, b) for a, b in pairs if a > 0 and b < 89]
    assert len(running) > 20
    assert all(b - a == 15 for a, b in running)


def test_overlay_layout_and_alignment(qtbot, window):
    wait_shown(qtbot, window, 30, 45)
    window.layout_box.setCurrentIndex(LAYOUTS.index("Overlay"))
    assert not window.panes[1].isVisible() and window.overlay.isVisible()
    assert not window.overlay.is_empty()
    assert window.overlay.scale() == 1  # same resolution: no scaling needed
    assert window.overlay.opacity() == pytest.approx(0.5)  # half-transparent from the start
    window.opacity.setValue(30)
    assert window.overlay.opacity() == pytest.approx(0.3)

    aligner = window.aligner
    alt = Qt.KeyboardModifier.AltModifier
    assert aligner.press(QPointF(10, 10), Qt.MouseButton.LeftButton, alt, None)
    aligner.move(QPointF(30, 15), Qt.MouseButton.LeftButton, alt)
    aligner.release(QPointF(30, 15), Qt.MouseButton.LeftButton, alt)
    assert (window.overlay.pos().x(), window.overlay.pos().y()) == (20, 5)
    assert aligner.wheel(QPointF(50, 50), 120, alt)
    assert window.overlay.scale() == pytest.approx(1.02)
    assert not aligner.press(
        QPointF(1, 1), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, None
    )
    window.reset_align.click()
    assert window.overlay.scale() == 1 and window.overlay.pos().x() == 0

    window.layout_box.setCurrentIndex(LAYOUTS.index("Over-under"))
    assert window.panes[1].isVisible() and not window.overlay.isVisible()
    assert window.splitter.orientation() == Qt.Orientation.Vertical


def test_keyboard_in_compare_window(qtbot, window):
    wait_shown(qtbot, window, 30, 45)
    QTest.keyClick(window, Qt.Key.Key_Right)
    wait_shown(qtbot, window, 31, 46)
    QTest.keyClick(window, Qt.Key.Key_Period)  # B one frame later
    wait_shown(qtbot, window, 31, 47)


def test_opened_from_compare_runs(qtbot, clips, tmp_path, monkeypatch):
    from skianalys.ui import compare_dialog
    from skianalys.ui.main_window import MainWindow

    main = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(main)
    main.open_video(clips[1])

    def choose_both(dialog):  # instead of the modal exec(): tick both, press the button
        assert dialog.side_button.isEnabled()
        dialog._choose_side_by_side()

    monkeypatch.setattr(compare_dialog.CompareDialog, "exec", choose_both)
    opened = []
    monkeypatch.setattr(main, "open_compare", lambda a, b: opened.append((a, b)))
    main.compare_runs()
    assert opened == [(clips[1], clips[0])]  # the open clip goes on the left
    main.close()


def drop(target, paths):
    """Drag files onto ``target`` and drop them, as from Explorer."""
    from PySide6.QtCore import QMimeData, QPoint, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent
    from PySide6.QtWidgets import QApplication

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    action, none = Qt.DropAction.CopyAction, Qt.MouseButton.NoButton
    enter = QDragEnterEvent(QPoint(5, 5), action, mime, none, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, enter)
    dropped = QDropEvent(QPointF(5, 5), action, mime, none, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, dropped)
    return enter.isAccepted() and dropped.isAccepted()


@pytest.fixture
def empty(qtbot):
    w = CompareView()
    qtbot.addWidget(w)
    w.show()
    return w


def test_opens_with_two_empty_slots(qtbot, empty, clips):
    assert empty.pair is None and empty.playbacks == [None, None]
    for pane in empty.panes:
        assert pane.stack.currentWidget() is pane.placeholder
        assert not pane.play_button.isEnabled()
    assert not empty.sync_button.isEnabled()
    assert "Open video A and B" in empty.position_label.text()

    assert empty.load(0, clips[0])
    assert empty.pair is None  # one video: it plays, but there is nothing to sync yet
    assert empty.panes[0].stack.currentWidget() is empty.panes[0].view
    assert "Open video B" in empty.position_label.text()
    QTest.keyClick(empty, Qt.Key.Key_Right)  # the shared keys work on the only video
    qtbot.waitUntil(lambda: empty.playbacks[0].shown_index == 1, timeout=3000)

    assert empty.load(1, clips[1])
    assert empty.pair is not None and empty.sync_button.isEnabled()
    assert empty.sync_box.currentText() == "Gate 3"
    wait_shown(qtbot, empty, 30, 45)


def test_each_video_plays_on_its_own(qtbot, window):
    wait_shown(qtbot, window, 30, 45)
    next_b = window.panes[1].buttons[3]
    next_b.click()
    next_b.click()
    wait_shown(qtbot, window, 30, 47)  # only B moved
    assert "B moved on its own" in window.position_label.text()
    window.panes[0].timeline.scrubbed.emit(10)
    wait_shown(qtbot, window, 10, 47)

    window.panes[0].play_button.click()
    assert window.playbacks[0].playing and not window.playbacks[1].playing
    qtbot.waitUntil(lambda: window.playbacks[0].shown_index > 12, timeout=3000)
    window.panes[0].play_button.click()
    assert not window.playbacks[0].playing
    assert window.playbacks[1].shown_index == 47


def test_sync_button_lines_up_the_frames_shown(qtbot, window):
    window.panes[0].timeline.scrubbed.emit(10)
    window.panes[1].timeline.scrubbed.emit(20)
    wait_shown(qtbot, window, 10, 20)
    window.sync_button.click()
    assert window.sync_box.currentText() == "Synced frames"
    assert window.position_label.text() == "+0.00 s from Synced frames"
    window.together_buttons[2].click()  # both one frame on
    wait_shown(qtbot, window, 11, 21)
    window.pair.step(5)
    wait_shown(qtbot, window, 16, 26)

    # Sync again elsewhere: the same entry, new frames.
    window.panes[1].timeline.scrubbed.emit(40)
    window.sync_button.click()
    assert [window.sync_box.itemText(i) for i in range(window.sync_box.count())].count(
        "Synced frames"
    ) == 1
    window.pair.step(1)
    wait_shown(qtbot, window, 17, 41)


def test_shared_controls_carry_on_from_a_video_moved_alone(qtbot, window):
    wait_shown(qtbot, window, 30, 45)  # synced at gate 3
    for _ in range(5):
        window.panes[1].buttons[3].click()
    wait_shown(qtbot, window, 30, 50)
    QTest.keyClick(window, Qt.Key.Key_Right)  # B stays, A lines up with it, both step
    wait_shown(qtbot, window, 36, 51)
    assert window.position_label.text().endswith("from Gate 3")


def test_drop_videos_on_the_slots(qtbot, empty, clips):
    assert drop(empty.panes[1].view.viewport(), [clips[0]])  # through the picture
    assert empty.paths == [None, clips[0]]
    assert drop(empty.panes[0], [clips[1], clips[0]])  # two: this slot, then the other
    assert empty.paths == [clips[1], clips[0]]
    assert empty.pair is not None
    assert not drop(empty.panes[0], [clips[0].with_suffix(".txt")])  # not a video
    assert empty.paths == [clips[1], clips[0]]


def test_drop_on_the_main_window(qtbot, clips, tmp_path, monkeypatch):
    from skianalys.ui.main_window import MainWindow

    main = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(main)
    main.show()
    assert drop(main.welcome, [clips[0]])
    assert main.document.video_path == clips[0]
    assert drop(main.view.viewport(), [clips[1]])  # onto the video that is open
    assert main.document.video_path == clips[1]

    opened = []
    monkeypatch.setattr(main, "open_compare", lambda a, b: opened.append((a, b)))
    assert drop(main.view.viewport(), clips)
    assert opened == [clips]
    main.close()


def test_side_by_side_is_a_page_of_the_main_window(qtbot, clips, tmp_path):
    from PySide6.QtWidgets import QApplication

    from skianalys.ui.main_window import MainWindow

    main = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(main)
    with qtbot.waitExposed(main):
        main.show()
    main.activateWindow()  # shortcuts only reach the active window
    qtbot.waitUntil(main.isActiveWindow, timeout=3000)
    assert main.side_action.isEnabled()  # also before a video is open
    main.open_video(clips[0])
    docks = main.timing_dock.isVisible()

    main.side_action.trigger()
    view = main.compare_view
    assert main.stack.currentWidget() is view
    assert [w for w in QApplication.topLevelWidgets() if w.isVisible()] == [main]
    assert view.paths == [clips[0], None]  # the open video goes in A
    assert not main.timing_dock.isVisible()  # the video's panels are put away
    assert not main.main_toolbar.isVisible() and not main.statusBar().isVisible()
    assert view.menu.menuAction() in main.menuBar().actions()
    assert main.windowTitle() == "Skianalys - Side by side - Hugo A (4)"

    view.load(1, clips[1])
    wait_shown(qtbot, view, 30, 45)
    single = main.playback.index
    QTest.keyClick(main, Qt.Key.Key_Right)  # the page's keys, not the single video's
    wait_shown(qtbot, view, 31, 46)
    assert main.playback.index == single

    QTest.keyClick(main, Qt.Key.Key_W, CTRL)  # Ctrl+W: back to the video
    assert main.compare_view is None
    assert main.stack.currentWidget() is main.player_page
    assert main.timing_dock.isVisible() == docks
    assert main.main_toolbar.isVisible() and main.statusBar().isVisible()
    assert view.menu.menuAction() not in main.menuBar().actions()
    assert main.windowTitle() == "Skianalys - Oslo 260908 SL Hugo A (4).mp4"
    QTest.keyClick(main, Qt.Key.Key_Right)
    qtbot.waitUntil(lambda: main.playback.index == single + 1, timeout=3000)

    assert drop(main.view.viewport(), clips)  # two videos: side by side, both in
    assert main.compare_view.paths == list(clips)
    main.compare_view.close_button.click()
    assert main.compare_view is None
    main.close()


def test_videos_fill_their_area(qtbot, window):
    """The video areas take the videos' own shape (160x96 here): no bars around them,
    controls right under them, and everything fits in a short window too."""
    from PySide6.QtGui import QPalette

    def settle():
        qtbot.wait(50)

    window.resize(1000, 1000)  # tall: as wide as the panes allow
    settle()
    width = min(pane.width() for pane in window.panes) - 4  # both get the same height
    for pane in window.panes:
        assert pane.stack.height() == int(width * 0.6)
        assert pane.view.backgroundBrush().color() == pane.palette().color(
            QPalette.ColorRole.Window
        )
    assert window.shared_bar.geometry().bottom() < window.height()

    window.resize(1400, 420)  # wide and short: as tall as the page allows
    settle()
    for pane in window.panes:
        assert pane.stack.height() < (pane.width() - 4) * 0.6
    assert window.shared_bar.geometry().bottom() <= window.height()

    window.resize(1000, 900)
    window.layout_box.setCurrentIndex(LAYOUTS.index("Over-under"))
    settle()
    assert window.panes[1].geometry().bottom() < window.splitter.height()
    assert window.shared_bar.geometry().bottom() <= window.height()
