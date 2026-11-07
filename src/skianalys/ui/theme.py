"""Colour themes: dark (the default: the video stands out, less glare outdoors) and light."""

from __future__ import annotations

from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleFactory

ACCENT = QColor("#2d8cf0")

# Small additions to the Fusion style: flat toolbar buttons with a clear "on" state, so
# toggles like Skeleton or the chosen drawing tool are easy to read.
STYLE = """
QToolBar { border: none; spacing: 2px; padding: 3px; }
QToolBar::separator { background: palette(mid); width: 1px; height: 1px; margin: 4px; }
QToolButton { border: 1px solid transparent; border-radius: 5px; padding: 4px; }
QToolButton:hover { background: palette(midlight); }
QToolButton:checked { background: palette(highlight); color: palette(highlighted-text); }
QToolButton:checked:disabled { background: transparent; }
QToolButton:disabled { color: palette(mid); }
QDockWidget::title { padding: 5px 8px; }
QTabBar::tab { padding: 6px 14px; }
"""


def dark_palette() -> QPalette:
    window, base, text = QColor("#232427"), QColor("#18191b"), QColor("#e6e7e9")
    button, dim = QColor("#2e3034"), QColor("#7c8088")
    p = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, window),
        (QPalette.ColorRole.WindowText, text),
        (QPalette.ColorRole.Base, base),
        (QPalette.ColorRole.AlternateBase, QColor("#202124")),
        (QPalette.ColorRole.Text, text),
        (QPalette.ColorRole.Button, button),
        (QPalette.ColorRole.ButtonText, text),
        (QPalette.ColorRole.BrightText, QColor("#ffffff")),
        (QPalette.ColorRole.ToolTipBase, QColor("#2e3034")),
        (QPalette.ColorRole.ToolTipText, text),
        (QPalette.ColorRole.PlaceholderText, dim),
        (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, QColor("#ffffff")),
        (QPalette.ColorRole.Link, QColor("#6cb4ff")),
        (QPalette.ColorRole.LinkVisited, QColor("#b39dff")),
        (QPalette.ColorRole.Light, QColor("#3d4046")),
        (QPalette.ColorRole.Midlight, QColor("#36383d")),
        (QPalette.ColorRole.Mid, QColor("#55585f")),
        (QPalette.ColorRole.Dark, QColor("#141516")),
        (QPalette.ColorRole.Shadow, QColor("#000000")),
    ):
        p.setColor(role, color)
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        p.setColor(QPalette.ColorGroup.Disabled, role, dim)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor("#3a3d42"))
    return p


def light_palette() -> QPalette:
    app = QApplication.instance()
    p = app.style().standardPalette()
    p.setColor(QPalette.ColorRole.Highlight, ACCENT)
    p.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    return p


class _Style(QProxyStyle):
    """Fusion, with check boxes and radio buttons outlined so they stay visible on a dark
    background (Fusion outlines them in a darker shade of the window colour)."""

    def drawPrimitive(self, element, option, painter, widget=None) -> None:
        super().drawPrimitive(element, option, painter, widget)
        box = element == QStyle.PrimitiveElement.PE_IndicatorCheckBox
        if not (box or element == QStyle.PrimitiveElement.PE_IndicatorRadioButton):
            return
        if not is_dark(option.palette):
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(option.palette.color(QPalette.ColorRole.Mid), 1))
        painter.setBrush(QColor(0, 0, 0, 0))
        rect = QRectF(option.rect).adjusted(0.5, 0.5, -0.5, -0.5)
        if box:
            painter.drawRoundedRect(rect, 2, 2)
        else:
            painter.drawEllipse(rect)
        painter.restore()


_style: QProxyStyle | None = None  # kept alive here: the application doesn't own it


def apply_theme(dark: bool) -> None:
    global _style
    app = QApplication.instance()
    if _style is None:  # Fusion draws with the palette everywhere (Windows' style doesn't)
        _style = _Style(QStyleFactory.create("Fusion"))
        app.setStyle(_style)
    app.setPalette(dark_palette() if dark else light_palette())
    app.setStyleSheet(STYLE)  # (again: re-polishes every widget in the new palette)


def is_dark(palette: QPalette | None = None) -> bool:
    palette = palette or QApplication.palette()
    return palette.color(QPalette.ColorRole.Window).lightness() < 128


def muted(palette: QPalette | None = None) -> QColor:
    """For secondary text: dimmer than normal text, in either theme."""
    palette = palette or QApplication.palette()
    return palette.color(QPalette.ColorRole.PlaceholderText)


def warning_colour(palette: QPalette | None = None) -> QColor:
    """For text that needs attention (not an error): amber, readable in either theme."""
    return QColor("#ffb300") if is_dark(palette) else QColor("#b26a00")
