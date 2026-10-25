"""Side-by-side comparison of two runs on one clock."""

import shutil

import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtTest import QTest

from skianalys.core.clipdata import ClipData, save_clip_data
from skianalys.core.markers import Marker
from skianalys.core.timing import sync_points
from skianalys.ui.compare_window import LAYOUTS, CompareWindow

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
    w = CompareWindow(*clips)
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
