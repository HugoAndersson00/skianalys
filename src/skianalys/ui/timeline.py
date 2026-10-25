"""Scrub bar with time ticks, timing markers, loop region and playhead."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from skianalys.core.markers import Marker
from skianalys.core.video import ClipInfo

TICK_STEPS = (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300)
MARGIN = 10
TRACK_Y = 30  # centre line of the track; the marker band is above it
MARKER_HIT = 5  # pixels either side of a marker that grab it

GATE_COLORS = (QColor("#e0352b"), QColor("#2f6fdf"))  # alternating, like real gates
START_COLOR = QColor("#2fb34a")
EDGE_COLOR = QColor("#f2b705")


def format_time(seconds: float, decimals: int = 0) -> str:
    minutes, rest = divmod(seconds, 60)
    width = 3 + decimals if decimals else 2
    return f"{int(minutes)}:{rest:0{width}.{decimals}f}"


class Timeline(QWidget):
    scrubbed = Signal(int)
    marker_moved = Signal(str, int)  # marker id, new frame
    marker_menu_requested = Signal(str, QPoint)  # marker id, global position

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._info: ClipInfo | None = None
        self._index = 0
        self._loop: tuple[int | None, int | None] = (None, None)
        self._loop_active = False
        self._markers: list[Marker] = []
        self._dragging: Marker | None = None
        self._drag_frame = 0

    # --- state ---------------------------------------------------------------------------

    def set_clip(self, info: ClipInfo | None) -> None:
        self._info = info
        self._index = 0
        self._loop = (None, None)
        self._loop_active = False
        self._markers = []
        self._dragging = None
        self.update()

    def set_position(self, index: int) -> None:
        if index != self._index:
            self._index = index
            self.update()

    def set_loop(self, loop_in: int | None, loop_out: int | None, active: bool) -> None:
        self._loop = (loop_in, loop_out)
        self._loop_active = active
        self.update()

    def set_markers(self, markers: list[Marker]) -> None:
        self._markers = list(markers)
        self.update()

    @property
    def position(self) -> int:
        return self._index

    # --- geometry ------------------------------------------------------------------------
    # Positions are proportional to time, not frame number, so VFR clips line up with ticks.

    def _span(self) -> float:
        return max(self.width() - 2 * MARGIN, 1)

    def x_of(self, index: int) -> float:
        if not self._info or self._info.duration <= 0:
            return MARGIN
        return MARGIN + self._info.time_of(index) / self._info.duration * self._span()

    def index_at(self, x: float) -> int:
        if not self._info:
            return 0
        fraction = min(max((x - MARGIN) / self._span(), 0.0), 1.0)
        # Nearest frame, not the one before: half a frame interval of rounding.
        half_frame = 0.5 / self._info.average_fps if self._info.average_fps else 0.0
        return self._info.index_at(fraction * self._info.duration + half_frame)

    def marker_at(self, pos: QPointF) -> Marker | None:
        """The marker drawn under ``pos`` (in the marker band or on the track)."""
        if pos.y() > TRACK_Y + 8:
            return None
        best, best_distance = None, MARKER_HIT + 1
        for marker in self._markers:
            distance = abs(self.x_of(marker.frame) - pos.x())
            if distance < best_distance:
                best, best_distance = marker, distance
        return best

    # --- input ---------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if not self._info:
            return
        marker = self.marker_at(event.position())
        if event.button() == Qt.MouseButton.RightButton and marker:
            self.marker_menu_requested.emit(marker.id, event.globalPosition().toPoint())
        elif event.button() == Qt.MouseButton.LeftButton:
            if marker:
                self._dragging, self._drag_frame = marker, marker.frame
                self.scrubbed.emit(marker.frame)
            else:
                self.scrubbed.emit(self.index_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if not (event.buttons() & Qt.MouseButton.LeftButton and self._info):
            return
        frame = self.index_at(event.position().x())
        if self._dragging:
            self._drag_frame = frame
            self.update()
        self.scrubbed.emit(frame)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            marker, self._dragging = self._dragging, None
            if self._drag_frame != marker.frame:
                self.marker_moved.emit(marker.id, self._drag_frame)
            self.update()

    # --- painting ------------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        text = pal.color(QPalette.ColorRole.WindowText)
        accent = pal.color(QPalette.ColorRole.Highlight)
        h = self.height()

        track = QRectF(MARGIN, TRACK_Y - 3, self._span(), 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pal.color(QPalette.ColorRole.Mid))
        p.drawRoundedRect(track, 3, 3)
        if not self._info:
            return

        self._paint_loop(p, accent)
        self._paint_ticks(p, text)
        self._paint_markers(p, text)

        x = self.x_of(self._index)
        p.setPen(QPen(accent, 2))
        p.drawLine(QPointF(x, TRACK_Y - 12), QPointF(x, h - 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(accent)
        top = TRACK_Y - 14
        p.drawPolygon(QPolygonF([QPointF(x - 6, top), QPointF(x + 6, top), QPointF(x, top + 8)]))

    def _paint_markers(self, p: QPainter, text: QColor) -> None:
        font = QFont(p.font())
        font.setBold(True)
        font.setPointSizeF(max(font.pointSizeF() - 1.5, 7))
        p.setFont(font)
        for marker in self._markers:
            frame = self._drag_frame if marker is self._dragging else marker.frame
            x = self.x_of(frame)
            if marker.kind == "edge":
                p.setPen(QPen(QColor(0, 0, 0, 120), 1))
                p.setBrush(EDGE_COLOR)
                r = 4.5
                p.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(x, TRACK_Y - r),
                            QPointF(x + r, TRACK_Y),
                            QPointF(x, TRACK_Y + r),
                            QPointF(x - r, TRACK_Y),
                        ]
                    )
                )
                continue
            if marker.kind == "gate":
                color = GATE_COLORS[(marker.gate or 0) % 2]
            elif marker.kind in ("start", "finish"):
                color = START_COLOR if marker.kind == "start" else text
            else:
                color = QColor(text)
                color.setAlpha(170)
            p.setPen(QPen(color, 2))
            p.drawLine(QPointF(x, 14), QPointF(x, TRACK_Y + 4))
            p.setPen(color)
            label = QRectF(x - 20, 0, 40, 14)
            p.drawText(
                label, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, marker.short
            )

    def _paint_loop(self, p: QPainter, accent: QColor) -> None:
        loop_in, loop_out = self._loop
        left = self.x_of(loop_in) if loop_in is not None else None
        right = self.x_of(loop_out) if loop_out is not None else None
        if left is not None and right is not None:
            fill = QColor(accent)
            fill.setAlpha(90 if self._loop_active else 35)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawRect(QRectF(left, TRACK_Y - 8, right - left, 16))
        p.setPen(QPen(accent, 2))
        for x, sign in ((left, 1), (right, -1)):
            if x is not None:  # bracket shapes: [ for in, ] for out
                p.drawPolyline(
                    QPolygonF(
                        [
                            QPointF(x + 4 * sign, TRACK_Y - 9),
                            QPointF(x, TRACK_Y - 9),
                            QPointF(x, TRACK_Y + 9),
                            QPointF(x + 4 * sign, TRACK_Y + 9),
                        ]
                    )
                )

    def _paint_ticks(self, p: QPainter, color: QColor) -> None:
        assert self._info
        duration = self._info.duration
        if duration <= 0:
            return
        px_per_second = self._span() / duration
        step = next((s for s in TICK_STEPS if s * px_per_second >= 60), TICK_STEPS[-1])
        faint = QColor(color)
        faint.setAlpha(140)
        p.setPen(faint)
        font = QFont(p.font())
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        p.setFont(font)
        decimals = 1 if step < 1 else 0
        t = 0.0
        while t <= duration + 1e-9:
            x = MARGIN + t * px_per_second
            p.drawLine(QPointF(x, TRACK_Y + 5), QPointF(x, TRACK_Y + 10))
            label = format_time(t, decimals)
            rect = QRectF(x - 30, TRACK_Y + 11, 60, 16)
            p.drawText(rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, label)
            t += step
