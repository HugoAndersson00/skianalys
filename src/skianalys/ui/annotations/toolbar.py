"""Toolbar with the drawing tools, colours and line widths."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QToolBar, QToolButton, QWidget

from skianalys.ui.annotations.layer import TOOLS, AnnotationLayer
from skianalys.ui.icons import set_icon

TOOL_LABELS = {
    "select": "Select",
    "line": "Line",
    "arrow": "Arrow",
    "angle": "Angle",
    "circle": "Circle",
    "freehand": "Draw",
    "vertical": "Vertical",
    "text": "Text",
}
COLORS = [
    ("Red", "#ff3b30"),
    ("Yellow", "#ffd60a"),
    ("Green", "#30d158"),
    ("Cyan", "#64d2ff"),
    ("Magenta", "#ff2d92"),
    ("White", "#ffffff"),
    ("Black", "#000000"),
]
WIDTHS = [("Thin", 2.0), ("Medium", 3.0), ("Thick", 5.0), ("Extra thick", 8.0)]


def swatch(color: str, size: int = 16) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(120, 120, 120))
    painter.setBrush(QColor(color))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    painter.end()
    return QIcon(pixmap)


class DrawingToolBar(QToolBar):
    """Tools have shortcuts 1-8; Esc cancels or returns to Select (see the Edit menu).
    Icons only, with the names and keys in the tooltips, so it fits beside the video."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Drawing tools", parent)
        self.setObjectName("drawing")
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.layer: AnnotationLayer | None = None

        self.tool_actions: dict[str, QAction] = {}
        tools = QActionGroup(self)
        for number, tool in enumerate(TOOLS, start=1):
            action = QAction(TOOL_LABELS[tool], self)
            action.setCheckable(True)
            action.setShortcut(QKeySequence(str(number)))
            action.setToolTip(f"{TOOL_LABELS[tool]} ({number})")
            set_icon(action, tool)
            action.triggered.connect(lambda _=False, t=tool: self.layer and self.layer.set_tool(t))
            tools.addAction(action)
            self.addAction(action)
            self.tool_actions[tool] = action
        self.tool_actions["select"].setChecked(True)
        self.addSeparator()

        self.color_actions: dict[str, QAction] = {}
        colors = QActionGroup(self)
        color_menu = QMenu(self)
        for name, color in COLORS:
            action = QAction(swatch(color), name, self)
            action.setCheckable(True)
            action.setToolTip(f"{name} (new drawings and the selected one)")
            action.triggered.connect(
                lambda _=False, c=color: self.layer and self.layer.set_style(color=c)
            )
            colors.addAction(action)
            color_menu.addAction(action)
            self.color_actions[color] = action
        self.color_actions[COLORS[0][1]].setChecked(True)
        colors.triggered.connect(self._show_choices)
        self.color_button = self._menu_button("Colour", color_menu)

        self.width_actions: dict[float, QAction] = {}
        widths = QActionGroup(self)
        width_menu = QMenu(self)
        for name, width in WIDTHS:
            action = QAction(name, self)
            action.setCheckable(True)
            action.setToolTip(f"{name} lines (new drawings and the selected one)")
            set_icon(action, f"width:{width}")
            action.triggered.connect(lambda _=False, w=width: self._on_width(w))
            widths.addAction(action)
            width_menu.addAction(action)
            self.width_actions[width] = action
        self.width_actions[WIDTHS[1][1]].setChecked(True)
        widths.triggered.connect(self._show_choices)
        self.width_button = self._menu_button("Line width", width_menu)
        self._show_choices()
        self.set_layer(None)

    def _menu_button(self, tip: str, menu: QMenu) -> QToolButton:
        button = QToolButton()
        button.setToolTip(f"{tip} (new drawings and the selected one)")
        button.setMenu(menu)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.addWidget(button)
        return button

    def _show_choices(self) -> None:
        """The colour and width buttons show the current choice."""
        self.color_button.setIcon(swatch(self.current_color(), 20))
        width = self.current_width()
        self.width_button.setIcon(self.width_actions[width].icon())
        self.width_button.setProperty("skianalys_icon", f"width:{width}")

    def set_layer(self, layer: AnnotationLayer | None) -> None:
        self.layer = layer
        self.setEnabled(layer is not None)
        if layer is None:
            return
        layer.tool_changed.connect(self._on_tool_changed)
        layer.selection_changed.connect(self._show_selected_style)
        # A new clip starts with the tool and style currently chosen in the toolbar.
        layer.set_tool(self.current_tool())
        layer.color = self.current_color()
        layer.width = self.current_width()

    def current_tool(self) -> str:
        return next(t for t, a in self.tool_actions.items() if a.isChecked())

    def current_color(self) -> str:
        return next(c for c, a in self.color_actions.items() if a.isChecked())

    def current_width(self) -> float:
        return next(w for w, a in self.width_actions.items() if a.isChecked())

    def _on_width(self, width: float) -> None:
        if self.layer:
            self.layer.set_style(width=width)

    def _on_tool_changed(self, tool: str) -> None:
        self.tool_actions[tool].setChecked(True)

    def _show_selected_style(self) -> None:
        """Selecting a drawing picks up its style, so the toolbar always shows what the
        next drawing will look like."""
        drawing = self.layer.selected() if self.layer else None
        if drawing is None:
            return
        self.layer.color, self.layer.width = drawing.color, drawing.width
        if drawing.color in self.color_actions:
            self.color_actions[drawing.color].setChecked(True)
        if drawing.width in self.width_actions:
            self.width_actions[drawing.width].setChecked(True)
        self._show_choices()
