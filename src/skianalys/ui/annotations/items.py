"""Rendering of drawings. Geometry is in video pixels; strokes and labels in screen pixels."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QGraphicsItem

from skianalys.core.annotations import Drawing, angle_degrees

HANDLE_SIZE = 9  # screen pixels
OUTLINE = QColor(0, 0, 0, 110)  # keeps light colours visible on snow
EVERYWHERE = QRectF(-1e6, -1e6, 2e6, 2e6)  # few items: skip bounding-box bookkeeping

# Which points can be dragged individually (freehand and text only move as a whole).
HANDLE_KINDS = {"line", "arrow", "angle", "circle", "vertical"}


def text_font(drawing: Drawing) -> QFont:
    font = QFont()
    font.setPixelSize(round(12 + 2 * drawing.width))
    font.setBold(True)
    return font


def text_box(drawing: Drawing, scale: float) -> QRectF:
    """The text label's rectangle in video coordinates, at view scale ``scale``."""
    metrics = QFontMetricsF(text_font(drawing))
    pad = 4
    w = metrics.horizontalAdvance(drawing.text) + 2 * pad
    h = metrics.height() + 2 * pad
    x, y = drawing.points[0]
    return QRectF(x, y, w / scale, h / scale)


def _label(painter: QPainter, center: QPointF, text: str, color: QColor, font: QFont) -> None:
    """Text on a rounded backing that contrasts with the text colour."""
    painter.setFont(font)
    metrics = QFontMetricsF(font)
    w = metrics.horizontalAdvance(text) + 8
    h = metrics.height() + 4
    rect = QRectF(center.x() - w / 2, center.y() - h / 2, w, h)
    dark_text = color.lightness() < 90
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 190) if dark_text else QColor(0, 0, 0, 160))
    painter.drawRoundedRect(rect, 4, 4)
    painter.setPen(color)
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class DrawingItem(QGraphicsItem):
    def __init__(self, drawing: Drawing) -> None:
        super().__init__()
        self.drawing = drawing
        self.selected = False
        self.setZValue(10)

    def boundingRect(self) -> QRectF:
        return EVERYWHERE

    def set_selected(self, selected: bool) -> None:
        if selected != self.selected:
            self.selected = selected
            self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:
        d = self.drawing
        transform = painter.worldTransform()
        scale = transform.m11()
        pts = [transform.map(QPointF(x, y)) for x, y in d.points]
        if not pts:
            return
        painter.save()
        painter.resetTransform()  # draw in screen pixels from here on
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(d.color)
        pen = QPen(color, d.width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        outline = QPen(pen)
        outline.setColor(OUTLINE)
        outline.setWidthF(d.width + 2.5)

        def stroke(draw) -> None:
            for p in (outline, pen):
                painter.setPen(p)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                draw()

        if d.kind == "vertical":
            dashed = QPen(pen)
            dashed.setStyle(Qt.PenStyle.DashLine)
            for p in (outline, dashed):
                painter.setPen(p)
                painter.drawLine(pts[0], pts[1])
            top = min(pts, key=lambda p: p.y())
            font = QFont()
            font.setPixelSize(12)
            _label(painter, top - QPointF(0, 14), "vertical", color, font)
        elif d.kind in ("line", "arrow"):
            stroke(lambda: painter.drawLine(pts[0], pts[1]))
            if d.kind == "arrow":
                self._arrowhead(painter, pts[0], pts[1], color, d.width)
        elif d.kind == "angle":
            self._angle(painter, pts, stroke, color, d)
        elif d.kind == "circle":
            r = math.dist((pts[0].x(), pts[0].y()), (pts[1].x(), pts[1].y()))
            stroke(lambda: painter.drawEllipse(pts[0], r, r))
        elif d.kind == "freehand":
            path = QPainterPath(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            stroke(lambda: painter.drawPath(path))
        elif d.kind == "text":
            box = text_box(d, scale)
            rect = QRectF(pts[0], box.size() * scale)
            _label(painter, rect.center(), d.text, color, text_font(d))

        if self.selected:
            self._selection(painter, pts, scale)
        painter.restore()

    @staticmethod
    def _arrowhead(painter: QPainter, a: QPointF, b: QPointF, color: QColor, width: float):
        angle = math.atan2(b.y() - a.y(), b.x() - a.x())
        size = 3 * width + 9
        left = b - QPointF(math.cos(angle - 0.45), math.sin(angle - 0.45)) * size
        right = b - QPointF(math.cos(angle + 0.45), math.sin(angle + 0.45)) * size
        painter.setPen(QPen(OUTLINE, 1.5))
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([b, left, right]))

    @staticmethod
    def _angle(painter: QPainter, pts: list[QPointF], stroke, color: QColor, d: Drawing):
        if len(pts) == 2:  # still being drawn: only the first arm exists
            stroke(lambda: painter.drawLine(pts[0], pts[1]))
            return
        a, v, c = pts
        stroke(lambda: painter.drawPolyline(QPolygonF([a, v, c])))
        arm = min(math.hypot(*_xy(a - v)), math.hypot(*_xy(c - v)))
        radius = min(36.0, 0.45 * arm)
        if radius < 6:
            return
        # Qt arcs: degrees counter-clockwise from 3 o'clock, with y pointing up.
        start = math.degrees(math.atan2(-(a.y() - v.y()), a.x() - v.x()))
        end = math.degrees(math.atan2(-(c.y() - v.y()), c.x() - v.x()))
        span = (end - start + 540) % 360 - 180
        arc_rect = QRectF(v.x() - radius, v.y() - radius, 2 * radius, 2 * radius)
        painter.setPen(QPen(color, max(1.5, d.width * 0.6)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(arc_rect, round(start * 16), round(span * 16))
        # Label on the bisector, just outside the arc.
        mid = math.radians(start + span / 2)
        pos = v + QPointF(math.cos(mid), -math.sin(mid)) * (radius + 20)
        degrees = angle_degrees(d.points[0], d.points[1], d.points[2])
        font = QFont()
        font.setPixelSize(round(12 + 1.5 * d.width))
        font.setBold(True)
        _label(painter, pos, f"{degrees:.0f}°", color, font)

    def _selection(self, painter: QPainter, pts: list[QPointF], scale: float) -> None:
        d = self.drawing
        if d.kind in HANDLE_KINDS:
            painter.setPen(QPen(QColor(0, 0, 0), 1.5))
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            s = HANDLE_SIZE
            for p in pts:
                painter.drawRect(QRectF(p.x() - s / 2, p.y() - s / 2, s, s))
            return
        if d.kind == "text":
            rect = QRectF(pts[0], text_box(d, scale).size() * scale)
        else:
            xs, ys = [p.x() for p in pts], [p.y() for p in pts]
            rect = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        painter.setPen(QPen(QColor(255, 255, 255), 1, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(-4, -4, 4, 4))


def _xy(p: QPointF) -> tuple[float, float]:
    return p.x(), p.y()


class DrawingSet:
    """A clip's drawings shown read-only (e.g. in the compare window), fading by frame.

    With ``parent`` the items follow that item's position and scale (overlay mode).
    """

    def __init__(self, scene, drawings: list[Drawing], parent: QGraphicsItem | None = None):
        self.scene = scene
        self.items = [DrawingItem(d) for d in drawings]
        for item in self.items:
            if parent is not None:
                item.setParentItem(parent)
            else:
                scene.addItem(item)
        self.visible = True
        self.frame = 0

    def set_frame(self, index: int) -> None:
        self.frame = index
        for item in self.items:
            opacity = item.drawing.opacity_at(index)
            item.setOpacity(opacity)
            item.setVisible(self.visible and opacity > 0)

    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        self.set_frame(self.frame)

    def remove(self) -> None:
        for item in self.items:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.items.clear()
