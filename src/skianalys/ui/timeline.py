"""Scrub bar with time ticks, loop region and playhead. Markers and turn bands come in M3."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from skianalys.core.video import ClipInfo

TICK_STEPS = (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300)
MARGIN = 10


def format_time(seconds: float, decimals: int = 0) -> str:
    minutes, rest = divmod(seconds, 60)
    width = 3 + decimals if decimals else 2
    return f"{int(minutes)}:{rest:0{width}.{decimals}f}"


class Timeline(QWidget):
    scrubbed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(42)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._info: ClipInfo | None = None
        self._index = 0
        self._loop: tuple[int | None, int | None] = (None, None)
        self._loop_active = False

    # --- state ---------------------------------------------------------------------------

    def set_clip(self, info: ClipInfo | None) -> None:
        self._info = info
        self._index = 0
        self._loop = (None, None)
        self._loop_active = False
        self.update()

    def set_position(self, index: int) -> None:
        if index != self._index:
            self._index = index
            self.update()

    def set_loop(self, loop_in: int | None, loop_out: int | None, active: bool) -> None:
        self._loop = (loop_in, loop_out)
        self._loop_active = active
        self.update()

    @property
    def position(self) -> int:
        return self._index

    # --- geometry ------------------------------------------------------------------------

    def _span(self) -> float:
        return max(self.width() - 2 * MARGIN, 1)

    # Positions are proportional to time, not frame number, so VFR clips line up with ticks.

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

    # --- input ---------------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._info:
            self.scrubbed.emit(self.index_at(event.position().x()))

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton and self._info:
            self.scrubbed.emit(self.index_at(event.position().x()))

    # --- painting ------------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        text = pal.color(QPalette.ColorRole.WindowText)
        accent = pal.color(QPalette.ColorRole.Highlight)
        h = self.height()
        track_y = 14

        track = QRectF(MARGIN, track_y - 3, self._span(), 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pal.color(QPalette.ColorRole.Mid))
        p.drawRoundedRect(track, 3, 3)
        if not self._info:
            return

        self._paint_loop(p, accent, track_y, h)
        self._paint_ticks(p, text, track_y)

        x = self.x_of(self._index)
        p.setPen(QPen(accent, 2))
        p.drawLine(QPointF(x, 2), QPointF(x, h - 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(accent)
        p.drawPolygon(QPolygonF([QPointF(x - 6, 0), QPointF(x + 6, 0), QPointF(x, 8)]))

    def _paint_loop(self, p: QPainter, accent: QColor, track_y: float, h: int) -> None:
        loop_in, loop_out = self._loop
        left = self.x_of(loop_in) if loop_in is not None else None
        right = self.x_of(loop_out) if loop_out is not None else None
        if left is not None and right is not None:
            fill = QColor(accent)
            fill.setAlpha(90 if self._loop_active else 35)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawRect(QRectF(left, track_y - 8, right - left, 16))
        p.setPen(QPen(accent, 2))
        for x, sign in ((left, 1), (right, -1)):
            if x is not None:  # bracket shapes: [ for in, ] for out
                p.drawPolyline(
                    QPolygonF(
                        [
                            QPointF(x + 4 * sign, track_y - 9),
                            QPointF(x, track_y - 9),
                            QPointF(x, track_y + 9),
                            QPointF(x + 4 * sign, track_y + 9),
                        ]
                    )
                )

    def _paint_ticks(self, p: QPainter, color: QColor, track_y: float) -> None:
        assert self._info
        duration = self._info.duration
        if duration <= 0:
            return
        px_per_second = self._span() / duration
        step = next((s for s in TICK_STEPS if s * px_per_second >= 60), TICK_STEPS[-1])
        faint = QColor(color)
        faint.setAlpha(140)
        p.setPen(faint)
        font = p.font()
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        p.setFont(font)
        decimals = 1 if step < 1 else 0
        t = 0.0
        while t <= duration + 1e-9:
            x = MARGIN + t * px_per_second
            p.drawLine(QPointF(x, track_y + 5), QPointF(x, track_y + 10))
            label = format_time(t, decimals)
            rect = QRectF(x - 30, track_y + 11, 60, 16)
            p.drawText(rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, label)
            t += step
