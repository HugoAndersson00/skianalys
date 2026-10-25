"""Technique metrics over time, synced with the video."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from skianalys.core.analysis.turns import Turn
from skianalys.core.markers import Marker
from skianalys.core.pose.processing import Series
from skianalys.ui.pose_view import LEFT_COLOR, RIGHT_COLOR

GROUPS = {"lean": "Lean °", "knee": "Knees °", "hip": "Hips °"}
COLORS = {
    "Inclination": QColor("#8e24aa"),
    "Angulation": QColor("#2e7d32"),
    "Outside knee": QColor("#d81b60"),
    "Inside knee": QColor("#00897b"),
    "Left hip": LEFT_COLOR,
    "Right hip": RIGHT_COLOR,
}
TURN_TINTS = {"left": QColor(41, 182, 246, 28), "right": QColor(255, 112, 67, 28)}
GATE_PEN = pg.mkPen(QColor(120, 120, 120, 160), width=1, style=Qt.PenStyle.DashLine)


class AnglePanel(QWidget):
    """One plot per group, x = clip time in seconds; turns shaded by side. Gaps are
    frames where the joints aren't reliable. Click a plot to go to that moment."""

    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        pal = self.palette()
        self.text_color = pal.color(QPalette.ColorRole.WindowText)
        self.readout = QLabel()
        self.readout.setTextFormat(Qt.TextFormat.RichText)
        self.graphs = pg.GraphicsLayoutWidget()
        self.graphs.setBackground(pal.color(QPalette.ColorRole.Base))
        self.graphs.setMinimumHeight(150)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(self.readout)
        layout.addWidget(self.graphs, 1)

        self.times = np.zeros(0)
        self.series: list[Series] = []
        self.turns: list[Turn] = []
        self.plots: dict[str, pg.PlotItem] = {}
        self.playheads: list[pg.InfiniteLine] = []
        self.gate_lines: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []
        self.frame = 0
        self.graphs.scene().sigMouseClicked.connect(self._on_click)
        self.set_data(None, [], [])

    def color(self, series: Series) -> QColor:
        return COLORS.get(series.name, self.text_color)

    def set_data(self, times: np.ndarray | None, series: list[Series], turns: list[Turn]) -> None:
        self.graphs.clear()
        self.plots.clear()
        self.playheads.clear()
        self.gate_lines.clear()
        self.series, self.turns = series, turns
        if times is None or not series:
            self.times = np.zeros(0)
            self.readout.setText(
                "No tracking yet: <b>Analysis → Track skier</b> (T), then click the skier."
            )
            return
        self.times = times
        groups = [g for g in GROUPS if any(s.group == g for s in series)]
        first = None
        for row, group in enumerate(groups):
            plot = self.graphs.addPlot(row=row, col=0)
            plot.setLabel("left", GROUPS[group])
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setMouseEnabled(x=True, y=False)
            plot.setClipToView(True)
            for s in (s for s in series if s.group == group):
                plot.plot(times, s.values, pen=pg.mkPen(self.color(s), width=2), connect="finite")
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(QColor("#1e88e5"), width=2))
            line.setZValue(10)
            plot.addItem(line)
            self.playheads.append(line)
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            if row < len(groups) - 1:
                plot.hideAxis("bottom")
            self.plots[group] = plot
        list(self.plots.values())[-1].setLabel("bottom", "time (s)")
        first.setXRange(0, times[-1], padding=0.01)
        for turn in turns:  # shaded bands: blue for left turns, orange for right turns
            tint = TURN_TINTS.get(turn.side)
            for plot in self.plots.values() if tint else ():
                band = pg.LinearRegionItem(
                    (times[turn.start], times[turn.end]),
                    movable=False,
                    brush=pg.mkBrush(tint),
                    pen=pg.mkPen(None),
                )
                band.setZValue(-10)
                plot.addItem(band)
        self.set_frame(self.frame)

    def set_markers(self, markers: list[Marker]) -> None:
        """Gates and start/finish as dashed lines, to relate the curves to the course."""
        for plot, line in self.gate_lines:
            plot.removeItem(line)
        self.gate_lines.clear()
        for marker in markers:
            if marker.course_key is None:
                continue
            for i, plot in enumerate(self.plots.values()):
                line = pg.InfiniteLine(
                    marker.time,
                    angle=90,
                    pen=GATE_PEN,
                    label=marker.short if i == 0 else None,
                    labelOpts={"position": 0.88, "color": self.text_color},
                )
                plot.addItem(line)
                self.gate_lines.append((plot, line))

    def turn_at(self, index: int) -> tuple[int, Turn] | None:
        for number, turn in enumerate(self.turns, start=1):
            if turn.start <= index <= turn.end:
                return number, turn
        return None

    def set_frame(self, index: int) -> None:
        self.frame = index
        if not self.series or not 0 <= index < len(self.times):
            return
        for line in self.playheads:
            line.setValue(self.times[index])
        parts = []
        current = self.turn_at(index)
        if current:
            parts.append(f"<b>Turn {current[0]} ({current[1].side})</b>")
        for s in self.series:  # names in their curve's colour: the graphs' legend
            value = s.values[index]
            text = "–" if np.isnan(value) else f"{value:.0f}°"
            color = self.color(s).name()
            parts.append(f'<span style="color:{color}">{s.name}</span> <b>{text}</b>')
        self.readout.setText("&nbsp;&nbsp;&nbsp;".join(parts))

    def _on_click(self, event) -> None:
        if not self.plots or event.button() != Qt.MouseButton.LeftButton:
            return
        for plot in self.plots.values():
            if plot.sceneBoundingRect().contains(event.scenePos()):
                t = plot.vb.mapSceneToView(event.scenePos()).x()
                self.seek_requested.emit(int(np.argmin(np.abs(self.times - t))))
                return
