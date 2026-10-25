"""Joint angles over time, synced with the video."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from skianalys.core.markers import Marker
from skianalys.core.pose.processing import Pose, Series, angle_series
from skianalys.core.video import ClipInfo
from skianalys.ui.pose_view import LEFT_COLOR, RIGHT_COLOR

GROUPS = {"knee": "Knees °", "hip": "Hips °", "lean": "Lean °"}  # lean: + = to the right
GATE_PEN = pg.mkPen(QColor(120, 120, 120, 160), width=1, style=Qt.PenStyle.DashLine)


def _series_color(series: Series, text: QColor) -> QColor:
    if series.name.startswith("Left"):
        return LEFT_COLOR
    if series.name.startswith("Right"):
        return RIGHT_COLOR
    return text


class AnglePanel(QWidget):
    """One plot per angle group, x = clip time in seconds. Gaps are frames where the
    joints aren't reliable. Click a plot to go to that moment."""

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

        self.info: ClipInfo | None = None
        self.times = np.zeros(0)
        self.series: list[Series] = []
        self.plots: dict[str, pg.PlotItem] = {}
        self.playheads: list[pg.InfiniteLine] = []
        self.gate_lines: list[pg.InfiniteLine] = []
        self.frame = 0
        self.graphs.scene().sigMouseClicked.connect(self._on_click)
        self.set_pose(None, None)

    def set_pose(self, pose: Pose | None, info: ClipInfo | None) -> None:
        self.graphs.clear()
        self.plots.clear()
        self.playheads.clear()
        self.gate_lines.clear()
        self.info = info
        self.series = angle_series(pose) if pose is not None else []
        if not self.series or info is None:
            self.readout.setText(
                "No tracking yet: <b>Analysis → Track skier</b> (T), then click the skier."
            )
            return
        self.times = np.array([info.time_of(i) for i in range(info.frame_count)])
        first = None
        for row, (group, title) in enumerate(GROUPS.items()):
            plot = self.graphs.addPlot(row=row, col=0)
            plot.setLabel("left", title)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setMouseEnabled(x=True, y=False)
            plot.setClipToView(True)
            for series in (s for s in self.series if s.group == group):
                pen = pg.mkPen(_series_color(series, self.text_color), width=2)
                plot.plot(self.times, series.values, pen=pen, connect="finite")
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(QColor("#1e88e5"), width=2))
            plot.addItem(line)
            self.playheads.append(line)
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            if row < len(GROUPS) - 1:
                plot.hideAxis("bottom")
            self.plots[group] = plot
        self.plots["lean"].setLabel("bottom", "time (s)")
        first.setXRange(0, self.times[-1], padding=0.01)
        self.set_frame(self.frame)

    def set_markers(self, markers: list[Marker]) -> None:
        """Gates and start/finish as dashed lines, to relate angles to the course."""
        for line in self.gate_lines:
            for plot in self.plots.values():
                if line in plot.items:
                    plot.removeItem(line)
        self.gate_lines.clear()
        if not self.plots:
            return
        for marker in markers:
            if marker.course_key is None:
                continue
            for i, plot in enumerate(self.plots.values()):
                label = marker.short if i == 0 else None
                line = pg.InfiniteLine(
                    marker.time, angle=90, pen=GATE_PEN, label=label,
                    labelOpts={"position": 0.88, "color": self.text_color},
                )  # fmt: skip
                plot.addItem(line)
                self.gate_lines.append(line)

    def set_frame(self, index: int) -> None:
        self.frame = index
        if not self.series or not 0 <= index < len(self.times):
            return
        for line in self.playheads:
            line.setValue(self.times[index])
        parts = []
        for series in self.series:  # names in their curve's colour: the graphs' legend
            value = series.values[index]
            text = "–" if np.isnan(value) else f"{value:.0f}°"
            color = _series_color(series, self.text_color).name()
            parts.append(f'<span style="color:{color}">{series.name}</span> <b>{text}</b>')
        self.readout.setText("&nbsp;&nbsp;&nbsp;".join(parts))

    def _on_click(self, event) -> None:
        if not self.plots or self.info is None or event.button() != Qt.MouseButton.LeftButton:
            return
        for plot in self.plots.values():
            if plot.sceneBoundingRect().contains(event.scenePos()):
                t = plot.vb.mapSceneToView(event.scenePos()).x()
                half_frame = 0.5 / (self.info.average_fps or 25)
                self.seek_requested.emit(self.info.index_at(t + half_frame))
                return
