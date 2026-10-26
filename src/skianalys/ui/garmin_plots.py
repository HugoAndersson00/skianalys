"""Offline telemetry graphs and local GPS track, using native sample times."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget

from skianalys.core.garmin.alignment import MAX_SAMPLE_GAP_MS, GarminTrack
from skianalys.ui.angle_panel import PlayheadOverlay


class GarminPlots(QWidget):
    sample_chosen = Signal(object, bool)  # native sample, True = choose a sync anchor

    def __init__(self, parent=None):
        super().__init__(parent)
        self.track = None
        self.binding = None
        self._origin = (0.0, 0.0)
        self._metadata = {}
        self._course_drawn = False
        self._curves = []
        self._shown_seconds = 0.0
        self._shown_sample = None
        self.tabs = QTabWidget()
        self.graphs = pg.GraphicsLayoutWidget()
        self.playhead = PlayheadOverlay(self.graphs)
        self.gps = pg.PlotWidget()
        self.gps.setAspectLocked(True)
        self.gps.setLabel("bottom", "east", units="m")
        self.gps.setLabel("left", "north", units="m")
        self.gps.setMenuEnabled(False)
        self.tabs.addTab(self.graphs, "Measurements")
        self.tabs.addTab(self.gps, "GPS track")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)
        self.graphs.setMinimumHeight(210)
        self.gps.setMinimumHeight(210)
        self.graphs.scene().sigMouseClicked.connect(self._graph_clicked)
        self.plots = []
        self.dot = None
        self.set_data(None, None)

    def _style_plot(self, plot):
        color = self.palette().color(QPalette.ColorRole.WindowText)
        for name in ("left", "bottom"):
            plot.getAxis(name).setPen(color)
            plot.getAxis(name).setTextPen(color)
        plot.showGrid(x=True, y=True, alpha=0.15)
        plot.setMenuEnabled(False)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "graphs"):
            QTimer.singleShot(0, self._redraw_palette)

    def _redraw_palette(self):
        metadata = self._metadata
        seconds, sample = self._shown_seconds, self._shown_sample
        self.set_data(self.track, self.binding, force=True)
        self.set_course(metadata)
        self.show_time(seconds, sample)

    def set_data(self, track: GarminTrack | None, binding, *, force=False):
        if (
            not force
            and track is not None
            and track is self.track
            and self.binding
            and binding is not None
            and (self.binding.alignment_source == "unverified")
            == (binding.alignment_source == "unverified")
        ):
            # Adjusting the clock only moves the curves, not the GPS geometry.
            offset = binding.offset_ms if binding.alignment_source != "unverified" else 0
            for curve, xs, ys in self._curves:
                curve.setData(xs + offset / 1000, ys, connect="finite")
            self.binding = binding
            return
        self.track, self.binding = track, binding
        self.playhead.set_plots([])
        self.playhead.set_time(None)
        self._metadata = {}
        self._course_drawn = False
        self._curves = []
        self.graphs.clear()
        self.gps.clear()
        self.plots = []
        self.dot = None
        background = self.palette().color(QPalette.ColorRole.Base)
        self.graphs.setBackground(background)
        self.gps.setBackground(background)
        self._style_plot(self.gps.getPlotItem())
        if track is None or binding is None:
            return
        offset = binding.offset_ms if binding.alignment_source != "unverified" else 0
        for row, (field, label, factor, color) in enumerate(
            (
                ("speed_mps", "km/h", 3.6, "#42b8f5"),
                ("heart_rate_bpm", "bpm", 1.0, "#f27b91"),
                ("elevation_m", "m", 1.0, "#63cfa5"),
            )
        ):
            plot = self.graphs.addPlot(row=row, col=0)
            self._style_plot(plot)
            plot.setLabel("left", label)
            plot.setMouseEnabled(x=True, y=False)
            if self.plots:
                plot.setXLink(self.plots[0])
            xs, ys = [], []
            previous = None
            for sample in track.samples:
                if previous is not None and (sample.timestamp_ms - previous > MAX_SAMPLE_GAP_MS):
                    xs.append(float("nan"))
                    ys.append(float("nan"))
                xs.append(track.video_time_ms(sample, offset) / 1000)
                value = getattr(sample, field)
                ys.append(value * factor if value is not None else float("nan"))
                previous = sample.timestamp_ms
            xs = np.asarray(xs, dtype=float)
            ys = np.asarray(ys, dtype=float)
            curve = plot.plot(xs, ys, pen=pg.mkPen(color, width=2), connect="finite")
            self._curves.append((curve, xs - offset / 1000, ys))
            if row < 2:
                plot.hideAxis("bottom")
            self.plots.append(plot)
        label = "run time (s)" if binding.alignment_source == "unverified" else "video time (s)"
        self.plots[-1].setLabel("bottom", label)
        self.playhead.set_plots(self.plots)
        start = offset / 1000
        end = start + track.interval.duration_ms / 1000
        self.plots[0].setXRange(start, max(end, start + 0.1), padding=0.02)
        self._draw_gps()

    def _xy(self, latitude, longitude):
        lat, lon = self._origin
        return (
            math.radians(longitude - lon) * 6371000 * math.cos(math.radians(lat)),
            math.radians(latitude - lat) * 6371000,
        )

    def _draw_gps(self):
        valid = [sample for sample in self.track.samples if sample.has_position]
        if not valid:
            self.gps.addItem(
                pg.TextItem(
                    "No reliable GPS positions for this interval.",
                    color=self.palette().color(QPalette.ColorRole.WindowText),
                )
            )
            return
        self._origin = (valid[0].latitude_deg, valid[0].longitude_deg)
        xs, ys, previous = [], [], None
        for sample in self.track.samples:
            if not sample.has_position:
                xs.append(float("nan"))
                ys.append(float("nan"))
                previous = None
                continue
            if previous is not None and sample.timestamp_ms - previous > MAX_SAMPLE_GAP_MS:
                xs.append(float("nan"))
                ys.append(float("nan"))
            x, y = self._xy(sample.latitude_deg, sample.longitude_deg)
            xs.append(x)
            ys.append(y)
            previous = sample.timestamp_ms
        self.gps.plot(xs, ys, pen=pg.mkPen("#63cfa5", width=2), connect="finite")
        dots = pg.ScatterPlotItem(
            [{"pos": self._xy(s.latitude_deg, s.longitude_deg), "data": s} for s in valid],
            size=5,
            pen=None,
            brush=pg.mkBrush("#63cfa5"),
            hoverable=True,
        )
        dots.sigClicked.connect(self._gps_clicked)
        self.gps.addItem(dots)
        self.dot = pg.ScatterPlotItem(
            size=13, pen=pg.mkPen("#ffffff", width=2), brush=pg.mkBrush("#2d8cf0")
        )
        self.dot.setZValue(10)
        self.gps.addItem(self.dot)

    def set_course(self, metadata):
        if self._course_drawn and metadata == self._metadata:
            return
        self._metadata = metadata
        if self.track is None or not any(s.has_position for s in self.track.samples):
            return
        self._course_drawn = True
        course = metadata.get("course", {})
        points = course.get("inspection_polyline_lat_lon", [])
        if points:
            xy = np.asarray([self._xy(lat, lon) for lat, lon in points])
            course_line = self.gps.plot(xy[:, 0], xy[:, 1], pen=pg.mkPen("#888888", width=1))
            course_line.setZValue(-1)
        for name, symbol, color in (("start", "t", "#63cfa5"), ("finish", "s", "#f27b91")):
            marker = course.get(name)
            if marker:
                x, y = self._xy(marker["latitude_deg"], marker["longitude_deg"])
                self.gps.plot([x], [y], pen=None, symbol=symbol, symbolSize=12, symbolBrush=color)

    def show_time(self, seconds, sample=None):
        self._shown_seconds, self._shown_sample = seconds, sample
        aligned = self.binding and self.binding.alignment_source != "unverified"
        self.playhead.set_time(seconds if aligned else None)
        if self.dot is not None:
            if sample is not None and sample.has_position:
                x, y = self._xy(sample.latitude_deg, sample.longitude_deg)
                self.dot.setData([x], [y])
            else:
                self.dot.setData([], [])

    def _graph_clicked(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.track is None:
            return
        for plot in self.plots:
            if plot.sceneBoundingRect().contains(event.scenePos()):
                seconds = plot.vb.mapSceneToView(event.scenePos()).x()
                offset = self.binding.offset_ms
                if self.binding.alignment_source == "unverified":
                    offset = 0
                sample = self.track.at(
                    self.track.interval.start_utc_ms + round(seconds * 1000) - offset,
                )
                if sample is not None:
                    match = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                    self.sample_chosen.emit(sample, match)
                return

    def _gps_clicked(self, _item, points, event):
        if points:
            match = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.sample_chosen.emit(points[0].data(), match)
