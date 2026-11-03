"""Line icons for toolbars and buttons, drawn from small SVGs in the text colour of the
current theme. ``set_icon`` remembers which icon an action or button has, so
``refresh_icons`` can redraw them all after the theme changes."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QObject, QRectF, Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QApplication, QToolButton

FILLED = 'fill="currentColor" stroke="none"'

# 24 x 24, drawn with a 2 px round stroke unless filled.
ICONS = {
    "feedback": '<path d="M5 3h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-8l-6 4v-4'
    'a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M7 8h10M7 12h7"/>',
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "play": f'<path d="M7 4.5v15l12-7.5z" {FILLED}/>',
    "pause": f'<rect x="6" y="5" width="4" height="14" rx="1" {FILLED}/>'
    f'<rect x="14" y="5" width="4" height="14" rx="1" {FILLED}/>',
    "prev_frame": f'<path d="M6 5v14"/><path d="M18 6v12l-9-6z" {FILLED}/>',
    "next_frame": f'<path d="M18 5v14"/><path d="M6 6v12l9-6z" {FILLED}/>',
    "first": f'<path d="M4 5v14"/><path d="M12 6v12l-7-6z" {FILLED}/>'
    f'<path d="M20 6v12l-7-6z" {FILLED}/>',
    "last": f'<path d="M20 5v14"/><path d="M12 6v12l7-6z" {FILLED}/>'
    f'<path d="M4 6v12l7-6z" {FILLED}/>',
    "loop": '<path d="M17 2l3 3-3 3"/><path d="M4 11V9a4 4 0 0 1 4-4h12"/>'
    '<path d="M7 22l-3-3 3-3"/><path d="M20 13v2a4 4 0 0 1-4 4H4"/>',
    "track": '<circle cx="12" cy="12" r="8"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>'
    f'<circle cx="12" cy="12" r="2" {FILLED}/>',
    "skeleton": '<circle cx="12" cy="4.5" r="2"/><path d="M12 7v7M6.5 10.5 12 9l5.5 1.5"/>'
    '<path d="M12 14l-4 7M12 14l4 7"/>',
    "ski_path": '<path d="M17 3.5h-5a4.25 4.25 0 0 0 0 8.5h1a4.25 4.25 0 0 1 0 8.5H8"/>'
    f'<circle cx="7" cy="20.5" r="2" {FILLED}/>',
    "follow": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3'
    'M8 20H5a1 1 0 0 1-1-1v-3"/><circle cx="12" cy="12" r="3"/>',
    "fullscreen": '<path d="M4 9V5a1 1 0 0 1 1-1h4M15 4h4a1 1 0 0 1 1 1v4M20 15v4a1 1 0 0 1-1 1h-4'
    'M9 20H5a1 1 0 0 1-1-1v-4"/>',
    "fullscreen_exit": '<path d="M9 4v4a1 1 0 0 1-1 1H4M15 4v4a1 1 0 0 0 1 1h4M20 15h-4'
    'a1 1 0 0 0-1 1v4M9 20v-4a1 1 0 0 0-1-1H4"/>',
    "compare": '<path d="M3 20h18"/><path d="M6 20v-6M11 20V6M16 20v-9"/>',
    "side_by_side": '<rect x="3" y="4" width="8" height="16" rx="1.5"/>'
    '<rect x="13" y="4" width="8" height="16" rx="1.5"/>',
    "snapshot": '<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1'
    'V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.5"/>',
    "export": '<path d="M12 3v12M7 8l5-5 5 5"/>'
    '<path d="M5 14v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7'
    f'v.5"/><circle cx="12" cy="17" r="1" {FILLED}/>',
    # drawing tools
    "select": '<path d="M5 3l6.5 17 2.4-7.1L21 10.5z"/>',
    "line": f'<path d="M5 19L19 5"/><circle cx="5" cy="19" r="2" {FILLED}/>'
    f'<circle cx="19" cy="5" r="2" {FILLED}/>',
    "arrow": '<path d="M5 19L19 5M10 5h9v9"/>',
    "angle": '<path d="M20 19H4L15 5"/><path d="M10 19A6 6 0 0 0 7.7 14.3"/>',
    "circle": '<circle cx="12" cy="12" r="8"/>',
    "freehand": '<path d="M3 17c3-7 6 2 9-3s5-7 9-5"/>',
    "text": '<path d="M5 7V4h14v3M12 4v16M9 20h6"/>',
    "vertical": f'<path d="M8 3h8M12 3v14"/><path d="M8.5 17h7L12 21.5z" {FILLED}/>',
}


def _svg(body: str, color: QColor) -> bytes:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
    )
    return svg.replace("currentColor", color.name()).encode()


def render(body: str, color: QColor, size: int) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(_svg(body, color))).render(painter, QRectF(0, 0, size, size))
    painter.end()
    return pixmap


def make_icon(body: str) -> QIcon:
    """An icon in the theme's text colour (and its dimmed disabled colour)."""
    palette = QApplication.palette()
    normal = palette.color(QPalette.ColorRole.ButtonText)
    disabled = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText)
    on = palette.color(QPalette.ColorRole.HighlightedText)  # on a checked (highlighted) button
    icon = QIcon()
    for size in (16, 20, 24, 32, 40, 48):
        icon.addPixmap(render(body, normal, size), QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(render(body, on, size), QIcon.Mode.Normal, QIcon.State.On)
        icon.addPixmap(render(body, disabled, size), QIcon.Mode.Disabled, QIcon.State.Off)
        icon.addPixmap(render(body, disabled, size), QIcon.Mode.Disabled, QIcon.State.On)
    return icon


def icon(name: str) -> QIcon:
    """A named icon; "width:<w>" is a line of drawing width w, for picking line widths."""
    if name.startswith("width:"):
        width = min(float(name[6:]), 9) * 0.9
        return make_icon(f'<path d="M4 12h16" stroke-width="{width:.1f}"/>')
    return make_icon(ICONS[name])


PROPERTY = "skianalys_icon"


def set_icon(target: QAction | QAbstractButton, name: str) -> None:
    target.setProperty(PROPERTY, name)
    target.setIcon(icon(name))


def icon_button(name: str, text: str, tip: str, slot) -> QToolButton:
    """A flat icon button for the player controls (``text`` names it for tests and
    screen readers; the tooltip says what it does and its key)."""
    button = QToolButton()
    set_icon(button, name)
    button.setText(text)
    button.setToolTip(tip)
    button.setIconSize(button.iconSize() * 1.4)
    button.setAutoRaise(True)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.clicked.connect(slot)
    return button


def refresh_icons(root: QObject) -> None:
    """Redraw the icons set with ``set_icon`` under ``root`` in the current colours."""
    for kind in (QAction, QAbstractButton):
        for obj in root.findChildren(kind):
            name = obj.property(PROPERTY)
            if name:
                obj.setIcon(icon(name))
