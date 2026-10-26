"""Technique metrics over time, synced with the video."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from skianalys.core.analysis.turns import Turn
from skianalys.core.markers import Marker
from skianalys.core.pose.processing import Series
from skianalys.ui.pose_view import LEFT_COLOR, RIGHT_COLOR
from skianalys.ui.theme import is_dark

GROUPS = {"lean": "Lean °", "knee": "Knees °", "hip": "Hips °"}
COLORS = {
    "Inclination": QColor("#8e24aa"),
    "Angulation": QColor("#2e7d32"),
    "Outside knee": QColor("#d81b60"),
    "Inside knee": QColor("#00897b"),
    "Left hip": LEFT_COLOR,
    "Right hip": RIGHT_COLOR,
}
# Lighter shades of the same colours for the dark theme.
DARK_COLORS = {
    "Inclination": QColor("#ce93d8"),
    "Angulation": QColor("#81c784"),
    "Outside knee": QColor("#f48fb1"),
    "Inside knee": QColor("#4db6ac"),
}
TURN_TINTS = {"left": QColor(41, 182, 246, 28), "right": QColor(255, 112, 67, 28)}
SPAN = 1e4  # bands and gate lines reach far beyond any angle
UPDATE_INTERVAL_MS = 80  # during playback the graphs follow at ~12 updates/s
GATE_PEN = pg.mkPen(QColor(120, 120, 120, 160), width=1, style=Qt.PenStyle.DashLine)


PLAYHEAD_COLOR = QColor("#1e88e5")


class PlayheadOverlay(QWidget):
    """The playhead, drawn on a transparent layer over the plots: moving it repaints a
    thin strip instead of every curve, band and grid line (pyqtgraph redraws a whole plot
    when an item in it moves, which made playback with the graphs open stutter)."""

    def __init__(self, graphs: pg.GraphicsLayoutWidget) -> None:
        super().__init__(graphs.viewport())
        self.graphs = graphs
        self.plots: list[pg.PlotItem] = []
        self.time: float | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        graphs.viewport().installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Resize:
            self.setGeometry(self.graphs.viewport().rect())
        return False

    def set_plots(self, plots: list[pg.PlotItem]) -> None:
        self.plots = plots
        for plot in plots:  # panning or zooming a plot moves the line too
            plot.vb.sigXRangeChanged.connect(self.update)
            plot.vb.sigResized.connect(self.update)
        self.raise_()
        self.update()

    def _strip(self) -> QRect | None:
        x = self._x()
        return QRect(round(x) - 3, 0, 7, self.height()) if x is not None else None

    def _x(self) -> float | None:
        if self.time is None or not self.plots:
            return None
        scene = self.plots[0].vb.mapViewToScene(QPointF(self.time, 0))
        return self.graphs.mapFromScene(scene).x()

    def set_time(self, time: float | None) -> None:
        old = self._strip()
        self.time = time
        for strip in (old, self._strip()):
            if strip is not None:
                self.update(strip)

    def paintEvent(self, event) -> None:
        x = self._x()
        if x is None:
            return
        painter = QPainter(self)
        painter.setPen(QPen(PLAYHEAD_COLOR, 2))
        for plot in self.plots:
            area = plot.vb.sceneBoundingRect()
            top = self.graphs.mapFromScene(area.topLeft()).y()
            bottom = self.graphs.mapFromScene(area.bottomLeft()).y()
            painter.drawLine(QPointF(x, top), QPointF(x, bottom))


class AnglePanel(QWidget):
    """One plot per group, x = clip time in seconds; turns shaded by side. Gaps are
    frames where the joints aren't reliable. Click a plot to go to that moment."""

    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.readout = QLabel()
        self.readout.setTextFormat(Qt.TextFormat.RichText)
        self.graphs = pg.GraphicsLayoutWidget()
        self._take_palette()
        self.graphs.setMinimumHeight(150)
        self.playhead = PlayheadOverlay(self.graphs)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.addWidget(self.readout)
        layout.addWidget(self.graphs, 1)

        self.times = np.zeros(0)
        self.series: list[Series] = []
        self.turns: list[Turn] = []
        self.plots: dict[str, pg.PlotItem] = {}
        self.markers: list[Marker] = []
        self.gate_lines: list[tuple[pg.PlotItem, pg.GraphicsObject]] = []
        self.frame = 0
        # Redrawing the plots costs more than a video frame lasts, so playback updates are
        # coalesced: the first change is shown at once, later ones at most every 80 ms.
        self._cooldown = QTimer(self)
        self._cooldown.setSingleShot(True)
        self._cooldown.setInterval(UPDATE_INTERVAL_MS)
        self._cooldown.timeout.connect(self._flush)
        self._pending = False
        self.graphs.scene().sigMouseClicked.connect(self._on_click)
        self.set_data(None, [], [])

    def color(self, series: Series) -> QColor:
        if self.dark and series.name in DARK_COLORS:
            return DARK_COLORS[series.name]
        return COLORS.get(series.name, self.text_color)

    def _take_palette(self) -> None:
        pal = self.palette()
        self.text_color = pal.color(QPalette.ColorRole.WindowText)
        self.dark = is_dark(pal)
        self.axis_color = pal.color(QPalette.ColorRole.PlaceholderText)
        self.graphs.setBackground(pal.color(QPalette.ColorRole.Base))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:  # the theme changed: redraw in it
            # Later, not inside the theme change: rebuilding the plots deletes graphics
            # items Qt may still be updating, which crashes.
            QTimer.singleShot(0, self._redraw_in_palette)

    def _redraw_in_palette(self) -> None:
        self._take_palette()
        if self.series:
            self.set_data(self.times, self.series, self.turns)
            self.set_markers(self.markers)

    def set_data(self, times: np.ndarray | None, series: list[Series], turns: list[Turn]) -> None:
        self.graphs.clear()
        self.plots.clear()
        self.gate_lines.clear()
        self.series, self.turns = series, turns
        self.playhead.time = None
        self.playhead.set_plots([])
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
            for axis in ("left", "bottom"):  # in the theme's colours
                plot.getAxis(axis).setPen(self.axis_color)
                plot.getAxis(axis).setTextPen(self.axis_color)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.setMouseEnabled(x=True, y=False)
            plot.setClipToView(True)
            for s in (s for s in series if s.group == group):
                plot.plot(times, s.values, pen=pg.mkPen(self.color(s), width=2), connect="finite")
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            if row < len(groups) - 1:
                plot.hideAxis("bottom")
            self.plots[group] = plot
        list(self.plots.values())[-1].setLabel("bottom", "time (s)")
        self.playhead.set_plots(list(self.plots.values()))
        first.setXRange(0, times[-1], padding=0.01)
        # Shaded turns, blue for left and orange for right: one item per side and plot
        # (an item per turn made every redraw, i.e. every playhead move, much slower).
        for side, tint in TURN_TINTS.items():
            chosen = [t for t in turns if t.side == side]
            if not chosen:
                continue
            for plot in self.plots.values():
                bands = pg.BarGraphItem(
                    x0=[times[t.start] for t in chosen],
                    x1=[times[t.end] for t in chosen],
                    y0=-SPAN,
                    y1=SPAN,
                    brush=pg.mkBrush(tint),
                    pen=pg.mkPen(None),
                )
                bands.setZValue(-10)
                plot.addItem(bands, ignoreBounds=True)
        self.set_frame(self.frame)

    def set_markers(self, markers: list[Marker]) -> None:
        """Gates and start/finish as dashed lines, to relate the curves to the course."""
        self.markers = list(markers)
        for plot, line in self.gate_lines:
            plot.removeItem(line)
        self.gate_lines.clear()
        points = [m for m in markers if m.course_key is not None]
        if not points or not self.plots:
            return
        plots = list(self.plots.values())
        for marker in points:  # labelled lines in the top plot only
            line = pg.InfiniteLine(
                marker.time,
                angle=90,
                pen=GATE_PEN,
                label=marker.short,
                labelOpts={"position": 0.88, "color": self.text_color},
            )
            plots[0].addItem(line)
            self.gate_lines.append((plots[0], line))
        xs = np.repeat([m.time for m in points], 2)  # the other plots: one item each
        ys = np.tile([-SPAN, SPAN], len(points))
        for plot in plots[1:]:
            lines = pg.PlotCurveItem(xs, ys, pen=GATE_PEN, connect="pairs")
            plot.addItem(lines, ignoreBounds=True)
            self.gate_lines.append((plot, lines))

    def turn_at(self, index: int) -> tuple[int, Turn] | None:
        for number, turn in enumerate(self.turns, start=1):
            if turn.start <= index <= turn.end:
                return number, turn
        return None

    def set_frame(self, index: int) -> None:
        self.frame = index
        if self._cooldown.isActive():
            self._pending = True
            return
        self._show_frame()
        self._cooldown.start()

    def _flush(self) -> None:
        if self._pending:
            self._pending = False
            self._show_frame()
            self._cooldown.start()

    def _show_frame(self) -> None:
        index = self.frame
        if not self.series or not 0 <= index < len(self.times):
            return
        self.playhead.set_time(float(self.times[index]))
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
