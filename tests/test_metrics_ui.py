"""Technique metrics in the app: turns panel, vertical references, exports, comparison."""

import shutil

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog
from test_analysis import skier

from skianalys.core.clipdata import ClipData, save_clip_data
from skianalys.core.markers import Marker
from skianalys.core.pose.skeleton import K
from skianalys.core.pose.track import DETECTED, PoseTrack, save_track
from skianalys.ui.compare_dialog import CompareDialog
from skianalys.ui.main_window import MainWindow

FRAMES, FPS = 90, 30  # the test clip


def turning_track(period: float = 0.9) -> PoseTrack:
    """A skier swinging left and right: inclination ±40° with a period of 2 turns."""
    t = np.arange(FRAMES) / FPS
    lean = 40 * np.sin(np.pi * t / period)
    kps = np.stack([skier(v, v * 0.5) for v in lean]).astype(np.float32)
    return PoseTrack(
        kps, np.full((FRAMES, K), 0.9, np.float32), np.zeros((FRAMES, 4), np.float32),
        np.full(FRAMES, DETECTED, np.uint8), {"seconds": 1.0}, t,
    )  # fmt: skip


@pytest.fixture
def clip(tmp_path, cfr_video):
    video = shutil.copy(cfr_video, tmp_path / "Oslo 260908 SL Hugo A (4).mp4")
    save_track(video, turning_track())
    return video


@pytest.fixture
def window(qtbot, tmp_path, clip):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.resize(1100, 800)
    w.show()
    w.open_video(clip)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    return w


def test_turns_found_and_listed(window):
    stats = window.turn_stats
    assert len(stats) == 2  # 3 s of swinging with 0.9 s turns: 2 complete turns
    assert {s.turn.side for s in stats} == {"left", "right"}
    assert stats[0].duration == pytest.approx(0.9, abs=0.07)
    panel = window.turns_panel
    assert panel.table.rowCount() == 2 + 3  # turns + averages (left, right, all)
    assert "detected from the inclination" in panel.source.text()
    assert set(window.angle_panel.plots) == {"lean", "knee", "hip"}


def test_readout_names_the_turn(qtbot, window):
    turn = window.turn_stats[0].turn
    window.playback.seek((turn.start + turn.end) // 2)
    qtbot.waitUntil(
        lambda: window.playback.shown_index == (turn.start + turn.end) // 2, timeout=3000
    )
    # The graphs follow at most every 80 ms during playback: wait for them to catch up.
    qtbot.waitUntil(
        lambda: f"Turn 1 ({turn.side})" in window.angle_panel.readout.text(), timeout=1000
    )


def test_vertical_reference_changes_the_metrics(window):
    before = window.metrics.inclination.copy()
    window.drawing_toolbar.tool_actions["vertical"].trigger()
    view = window.view.viewport()
    a = window.view.mapFromScene(QPointF(40, 90))
    b = window.view.mapFromScene(QPointF(48, 10))  # a pole leaning ~5.7° right
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(view, b)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=b)
    assert [d.kind for d in window.document.data.drawings] == ["vertical"]
    shift = before - window.metrics.inclination
    assert np.nanmedian(shift) == pytest.approx(5.7, abs=0.4)
    window.undo_group.undo()
    assert np.allclose(window.metrics.inclination, before, equal_nan=True)


def test_edge_markers_define_the_turns(qtbot, window):
    for frame in (10, 40, 70):
        window.playback.seek(frame)
        qtbot.waitUntil(lambda f=frame: window.playback.shown_index == f, timeout=3000)
        QTest.keyClick(window, Qt.Key.Key_E)
    assert [(s.turn.start, s.turn.end) for s in window.turn_stats] == [(10, 40), (40, 70)]
    assert "from your edge change markers" in window.turns_panel.source.text()


def test_export_turns_and_metrics(window, tmp_path, monkeypatch):
    target = tmp_path / "out.csv"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), ""))
    )
    window.export_turns()
    lines = target.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0].split(lines[0][4])[:3] == ["Turn", "Side", "Start (s)"]  # ; or , separated
    assert len(lines) == 1 + 2 + 3
    window.export_metrics()
    lines = target.read_text(encoding="utf-8-sig").splitlines()
    assert "Inclination" in lines[0] and len(lines) == 1 + FRAMES


def test_technique_tab_compares_tracked_runs(qtbot, tmp_path, cfr_video):
    runs = {}
    for name, period in (
        ("Oslo 260908 SL Hugo A (4).mp4", 0.9),
        ("Oslo 260908 SL Ludvig (3).mp4", 0.7),
    ):
        video = shutil.copy(cfr_video, tmp_path / name)
        save_track(video, turning_track(period))
        gates = [Marker("gate", 0, 0.0, gate=1), Marker("gate", 89, 89 / FPS, gate=2)]
        save_clip_data(video, ClipData(markers=gates))
        runs[name] = video
    untracked = shutil.copy(cfr_video, tmp_path / "Oslo 260908 SL Svante (3).mp4")
    save_clip_data(
        untracked,
        ClipData(markers=[Marker("gate", 0, 0.0, gate=1), Marker("gate", 80, 80 / FPS, gate=2)]),
    )

    dialog = CompareDialog(tmp_path, runs["Oslo 260908 SL Hugo A (4).mp4"])
    qtbot.addWidget(dialog)
    dialog.tabs.setCurrentIndex(1)
    table = dialog.technique
    headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert set(headers) == {"Hugo A (4)", "Ludvig (3)", "Svante (3)"}
    by_name = {h: c for c, h in enumerate(headers)}
    assert table.item(0, by_name["Svante (3)"]).text() == "not tracked"
    # 0.7 s turns: 3 complete ones in 3 s (left, right, left); Hugo 0.9 s: 2
    assert table.item(0, by_name["Ludvig (3)"]).text() == "2 / 1"
    assert table.item(0, by_name["Hugo A (4)"]).text() == "1 / 1"
    duration_left = table.item(1, by_name["Ludvig (3)"]).text()
    assert float(duration_left) == pytest.approx(0.7, abs=0.07)
