"""The app icon, drawn in code (no image files to ship or keep in sync)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)


def icon_image(size: int = 256) -> QImage:
    """A snowy peak on blue with a slalom track curving down it."""
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    s = size / 256
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    sky = QLinearGradient(0, 0, 0, size)
    sky.setColorAt(0, QColor("#1e88e5"))
    sky.setColorAt(1, QColor("#0d47a1"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(sky)
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 48 * s, 48 * s)
    mountain = QPainterPath(QPointF(20 * s, 224 * s))
    for x, y in ((112, 56), (150, 112), (176, 88), (236, 224)):
        mountain.lineTo(x * s, y * s)
    mountain.closeSubpath()
    p.setBrush(QColor("#f5f9ff"))
    p.drawPath(mountain)
    track = QPainterPath(QPointF(112 * s, 72 * s))
    track.cubicTo(70 * s, 110 * s, 160 * s, 130 * s, 110 * s, 168 * s)
    track.cubicTo(70 * s, 196 * s, 150 * s, 205 * s, 128 * s, 224 * s)
    p.setPen(QPen(QColor("#e53935"), 12 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(track)
    p.end()
    return image


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(QPixmap.fromImage(icon_image(size)))
    return icon
