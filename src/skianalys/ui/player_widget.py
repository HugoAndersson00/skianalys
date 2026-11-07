"""Video display: a QGraphicsView so overlays can be layered on in video coordinates."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QTransform
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

MAX_ZOOM = 16.0
WHEEL_STEP = 1.25  # zoom factor per mouse-wheel notch


def to_qimage(image: np.ndarray, alpha: bool = False) -> QImage:
    """Wrap an RGB (3-channel) or BGRA (4-channel) array without copying.

    BGRA bytes are Qt's native RGB32 layout on little-endian machines, so Qt can draw
    them directly; with ``alpha``, the fourth byte is a (premultiplied) alpha channel.
    The QImage borrows the array's memory: keep the array alive.
    """
    h, w, channels = image.shape
    if channels == 4:
        fmt = QImage.Format.Format_ARGB32_Premultiplied if alpha else QImage.Format.Format_RGB32
    else:
        fmt = QImage.Format.Format_RGB888
    return QImage(image.data, w, h, image.strides[0], fmt)


def qtransform(h: np.ndarray) -> QTransform:
    """A 3x3 homography (column vectors: p' = H p) as a QTransform, which uses row
    vectors (p' = p M): so M is H transposed."""
    h = np.asarray(h, float)
    h = h / h[2, 2]
    return QTransform(
        h[0, 0], h[1, 0], h[2, 0], h[0, 1], h[1, 1], h[2, 1], h[0, 2], h[1, 2], h[2, 2]
    )


class FrameItem(QGraphicsItem):
    """Draws the current frame. Cheaper than QGraphicsPixmapItem: no QPixmap conversion."""

    def __init__(self) -> None:
        super().__init__()
        self._array: np.ndarray | None = None  # owns the memory the QImage points into
        self._image = QImage()
        self._offset = QPointF(0, 0)

    def set_image(self, array: np.ndarray, offset=(0, 0), alpha: bool = False) -> None:
        """Show ``array`` with its top-left at ``offset`` (item coordinates); ``alpha``:
        a premultiplied BGRA image to blend, e.g. a cut-out."""
        offset = QPointF(*offset)
        if array.shape[:2] != (self._image.height(), self._image.width()) or offset != self._offset:
            self.prepareGeometryChange()
        self._array = array
        self._offset = offset
        self._image = to_qimage(array, alpha)
        self.update()

    def clear(self) -> None:
        self.prepareGeometryChange()
        self._array = None
        self._image = QImage()
        self.update()

    @property
    def array(self) -> np.ndarray | None:
        """The image currently shown (as decoded), e.g. for snapshots."""
        return self._array

    def is_empty(self) -> bool:
        return self._image.isNull()

    def boundingRect(self) -> QRectF:
        return QRectF(self._offset.x(), self._offset.y(), self._image.width(), self._image.height())

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if not self._image.isNull():
            painter.drawImage(self._offset, self._image)


class PlayerView(QGraphicsView):
    """Shows one frame. Scene coordinates are video pixel coordinates.

    Zoom is relative to "fit to window" (1.0). The mouse wheel zooms around the cursor;
    dragging with the middle button (or the left button, off any drawing) pans while
    zoomed in; double-click fits again.
    """

    panned = Signal()  # the user dragged the view (e.g. to stop a follow cam)
    zoomed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.frame_item = FrameItem()
        self.scene().addItem(self.frame_item)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.zoom = 1.0
        self._pan_from: QPointF | None = None
        self.input_handler = None  # an AnnotationLayer, once a clip is open
        self.viewport().setMouseTracking(True)  # angle tool previews follow the mouse
        # The scene takes no drops: let dropped files through to the window to open them.
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)

    def show_image(self, image: np.ndarray) -> None:
        resized = image.shape[:2] != (
            int(self.frame_item.boundingRect().height()),
            int(self.frame_item.boundingRect().width()),
        )
        self.frame_item.set_image(image)
        if resized:
            self.scene().setSceneRect(self.frame_item.boundingRect())
            self.fit()

    def fit(self) -> None:
        self.zoom = 1.0
        if not self.frame_item.is_empty():
            self.fitInView(self.frame_item, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom_by(self, factor: float, around_mouse: bool = False) -> None:
        """Zoom around the view centre, or around the mouse pointer (for the wheel)."""
        new_zoom = min(max(self.zoom * factor, 1.0), MAX_ZOOM)
        if new_zoom == 1.0:
            self.fit()
            return
        anchor = QGraphicsView.ViewportAnchor
        self.setTransformationAnchor(
            anchor.AnchorUnderMouse if around_mouse else anchor.AnchorViewCenter
        )
        self.scale(new_zoom / self.zoom, new_zoom / self.zoom)
        self.zoom = new_zoom
        self.zoomed.emit()

    def zoom_to(self, zoom: float) -> None:
        """Zoom (relative to fit) around the view centre."""
        self.zoom_by(zoom / self.zoom)

    # --- events --------------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.zoom == 1.0:
            self.fit()

    def wheelEvent(self, event) -> None:
        wheel = getattr(self.input_handler, "wheel", None)  # optional handler hook
        # Qt turns Alt+wheel into horizontal scrolling, so take either direction.
        delta = event.angleDelta().y() or event.angleDelta().x()
        if wheel and wheel(self._scene_pos(event), delta, event.modifiers()):
            return
        if not self.frame_item.is_empty():
            self.zoom_by(WHEEL_STEP ** (event.angleDelta().y() / 120), around_mouse=True)

    # Mouse input goes to ``input_handler`` (the drawing layer) first, in scene coordinates.
    # Whatever it doesn't use pans the view: middle button always, left button when zoomed.

    def _scene_pos(self, event) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def mouseDoubleClickEvent(self, event) -> None:
        handler = self.input_handler
        if handler and handler.double_click(
            self._scene_pos(event),
            event.button(),
            event.modifiers(),
            event.globalPosition().toPoint(),
        ):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit()

    def mousePressEvent(self, event) -> None:
        handler = self.input_handler
        if (
            event.button() != Qt.MouseButton.MiddleButton
            and handler
            and handler.press(
                self._scene_pos(event),
                event.button(),
                event.modifiers(),
                event.globalPosition().toPoint(),
            )
        ):
            return
        pan_buttons = (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)
        if event.button() in pan_buttons and self.zoom > 1.0:
            self._pan_from = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self._pan_from is None:
            handler = self.input_handler
            if handler:
                handler.move(self._scene_pos(event), event.buttons(), event.modifiers())
            return
        delta = event.position() - self._pan_from
        self._pan_from = event.position()
        h, v = self.horizontalScrollBar(), self.verticalScrollBar()
        h.setValue(h.value() - round(delta.x()))
        v.setValue(v.value() - round(delta.y()))
        self.panned.emit()

    def mouseReleaseEvent(self, event) -> None:
        if self._pan_from is not None:
            self._pan_from = None
            self.viewport().unsetCursor()
            if self.input_handler and self.input_handler.tool != "select":
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        elif self.input_handler:
            self.input_handler.release(self._scene_pos(event), event.button(), event.modifiers())
