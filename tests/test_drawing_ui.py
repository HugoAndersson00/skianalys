"""Drawing tools driven by real mouse events on the player view."""

import shutil

import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest

from skianalys.core.annotations import angle_degrees
from skianalys.core.clipdata import load_clip_data, sidecar_path
from skianalys.core.video import probe
from skianalys.ui.annotations import layer as layer_module
from skianalys.ui.document import ClipDocument
from skianalys.ui.main_window import MainWindow

# Test frames are 160x96 video pixels.


@pytest.fixture
def clip(tmp_path, cfr_video):
    """A private copy of the test video: drawings are saved next to it."""
    return shutil.copy(cfr_video, tmp_path / "run.mp4")


@pytest.fixture
def window(qtbot, tmp_path, clip):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings)
    qtbot.addWidget(w)
    w.resize(900, 700)
    w.show()
    w.open_video(clip)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    yield w
    w.close()


def screen(window, x, y) -> QPoint:
    return window.view.mapFromScene(QPointF(x, y))


def drag(window, a, b, modifier=Qt.KeyboardModifier.NoModifier):
    viewport = window.view.viewport()
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, modifier, screen(window, *a))
    for t in (0.3, 0.6, 1.0):
        p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        QTest.mouseMove(viewport, screen(window, *p))
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, modifier, screen(window, *b))


def click(window, x, y, button=Qt.MouseButton.LeftButton):
    viewport = window.view.viewport()
    QTest.mouseMove(viewport, screen(window, x, y))
    QTest.mouseClick(viewport, button, Qt.KeyboardModifier.NoModifier, screen(window, x, y))
    QTest.qWait(300)  # stay clear of double-click timing between clicks


def drawings(window):
    return window.layer.data.drawings


def use_tool(window, tool):
    window.drawing_toolbar.tool_actions[tool].trigger()


def assert_point(actual, expected, tolerance=1.5):
    assert actual == pytest.approx(expected, abs=tolerance)


def test_draw_line_then_undo_redo(window):
    use_tool(window, "line")
    drag(window, (20, 20), (120, 70))
    assert len(drawings(window)) == 1
    line = drawings(window)[0]
    assert line.kind == "line" and line.frame == 0
    assert_point(line.points[0], (20, 20))
    assert_point(line.points[1], (120, 70))

    window.undo_group.undo()
    assert drawings(window) == []
    window.undo_group.redo()
    assert len(drawings(window)) == 1


def test_tiny_drag_is_ignored(window):
    use_tool(window, "arrow")
    drag(window, (50, 50), (50.2, 50.2))
    assert drawings(window) == []


def test_shift_snaps_line_to_45_degrees(window):
    use_tool(window, "line")
    drag(window, (20, 50), (120, 54), Qt.KeyboardModifier.ShiftModifier)
    (x1, y1), (x2, y2) = drawings(window)[0].points
    assert y2 == pytest.approx(y1, abs=0.5)


def test_angle_with_three_clicks(window):
    use_tool(window, "angle")
    click(window, 40, 20)  # first arm end
    click(window, 40, 70)  # vertex
    click(window, 110, 70)  # second arm end: a right angle
    assert len(drawings(window)) == 1
    assert angle_degrees(*drawings(window)[0].points) == pytest.approx(90, abs=2)


def test_escape_cancels_unfinished_angle(window):
    use_tool(window, "angle")
    click(window, 40, 20)
    click(window, 40, 70)
    window.layer.escape()
    click(window, 110, 70)  # now starts a new angle instead of finishing the old one
    assert drawings(window) == []


def test_freehand_and_circle(window):
    use_tool(window, "freehand")
    drag(window, (20, 20), (80, 60))
    use_tool(window, "circle")
    drag(window, (100, 50), (120, 50))
    kinds = [d.kind for d in drawings(window)]
    assert kinds == ["freehand", "circle"]
    assert len(drawings(window)[0].points) >= 3


def test_select_move_and_reshape(window):
    use_tool(window, "line")
    drag(window, (20, 20), (100, 20))
    use_tool(window, "select")
    line = drawings(window)[0]

    drag(window, (60, 20), (60, 50))  # grab the middle: moves the whole line
    assert_point(line.points[0], (20, 50))
    assert_point(line.points[1], (100, 50))

    drag(window, (100, 50), (130, 80))  # grab the end handle: reshapes
    assert_point(line.points[0], (20, 50))
    assert_point(line.points[1], (130, 80))

    window.undo_group.undo()
    window.undo_group.undo()
    assert_point(line.points[0], (20, 20))
    assert_point(line.points[1], (100, 20))


def test_delete_key_and_undo(qtbot, window):
    use_tool(window, "line")
    drag(window, (20, 20), (100, 60))
    assert window.layer.selected_id == drawings(window)[0].id  # new drawings are selected
    QTest.keySequence(window, QKeySequence(QKeySequence.StandardKey.Delete))
    assert drawings(window) == []
    window.undo_group.undo()
    assert len(drawings(window)) == 1


def test_drawings_vanish_when_the_video_moves(qtbot, window):
    use_tool(window, "line")
    drag(window, (20, 20), (100, 60))
    use_tool(window, "vertical")
    drag(window, (140, 90), (142, 10))
    assert [d.kind for d in drawings(window)] == ["line", "vertical"]

    window.playback.seek(1)  # play, step or scrub: the telestrator drawing is gone
    qtbot.waitUntil(lambda: window.layer.frame == 1, timeout=3000)
    assert [d.kind for d in drawings(window)] == ["vertical"]  # calibration stays
    assert len(window.layer.items) == 1

    window.playback.seek(0)  # coming back to its frame doesn't bring it back
    qtbot.waitUntil(lambda: window.layer.frame == 0, timeout=3000)
    assert [d.kind for d in drawings(window)] == ["vertical"]

    while window.undo_group.canUndo():  # undo can't resurrect it on another frame
        window.undo_group.undo()
    assert drawings(window) == []  # (the vertical reference was undone normally)


def test_style_applies_to_selection_and_new_drawings(window):
    use_tool(window, "line")
    drag(window, (20, 20), (100, 60))
    window.drawing_toolbar.color_actions["#ffd60a"].trigger()
    window.drawing_toolbar.width_box.setCurrentIndex(window.drawing_toolbar.width_box.findData(5.0))
    first = drawings(window)[0]
    assert (first.color, first.width) == ("#ffd60a", 5.0)
    drag(window, (20, 80), (100, 80))
    assert (drawings(window)[1].color, drawings(window)[1].width) == ("#ffd60a", 5.0)


def test_text_tool(monkeypatch, window):
    class FakeDialog:
        @staticmethod
        def getText(*args, **kwargs):
            return "Knee", True

    monkeypatch.setattr(layer_module, "QInputDialog", FakeDialog)
    use_tool(window, "text")
    click(window, 30, 30)
    assert [(d.kind, d.text) for d in drawings(window)] == [("text", "Knee")]
    use_tool(window, "select")
    assert window.layer.hit(QPointF(35, 33)) is drawings(window)[0]


def test_only_vertical_references_are_saved(qtbot, tmp_path, clip):
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = MainWindow(settings)
    qtbot.addWidget(w)
    w.show()
    w.open_video(clip)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    w.drawing_toolbar.tool_actions["arrow"].trigger()
    drag(w, (20, 20), (100, 60))
    w.drawing_toolbar.tool_actions["vertical"].trigger()
    drag(w, (140, 90), (142, 10))
    w.close()  # flushes the pending save
    saved = load_clip_data(clip).drawings
    assert [d.kind for d in saved] == ["vertical"]

    w2 = MainWindow(settings)
    qtbot.addWidget(w2)
    w2.open_video(clip)
    assert [d.id for d in w2.layer.data.drawings] == [saved[0].id]
    w2.close()


def test_corrupt_sidecar_is_backed_up(qtbot, clip):
    sidecar_path(clip).write_text("{ not json", encoding="utf-8")
    document = ClipDocument(clip, probe(clip))
    assert document.load_error and "moved to" in document.load_error
    assert document.data.drawings == []
    assert not sidecar_path(clip).exists()
    assert sidecar_path(clip).with_name(sidecar_path(clip).name + ".bak").exists()
