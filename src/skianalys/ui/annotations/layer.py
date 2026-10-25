"""Drawing tools, selection, editing and undo for one clip's drawings."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack
from PySide6.QtWidgets import QGraphicsView, QInputDialog

from skianalys.core.annotations import (
    Annotations,
    Drawing,
    distance_to,
    load_annotations,
    save_annotations,
    sidecar_path,
    snap_direction,
)
from skianalys.ui.annotations.items import HANDLE_KINDS, HANDLE_SIZE, DrawingItem, text_box

log = logging.getLogger(__name__)

TOOLS = ("select", "line", "arrow", "angle", "circle", "freehand", "text")
TOOL_HINTS = {
    "select": "Select: click a drawing to select, drag to move, drag its handles to reshape",
    "line": "Line: drag from start to end (Shift snaps to 45°)",
    "arrow": "Arrow: drag from start to end (Shift snaps to 45°)",
    "angle": "Angle: click the first point, then the vertex, then the second point",
    "circle": "Circle: drag from the centre outwards",
    "freehand": "Freehand: drag to draw",
    "text": "Text: click where the text should go",
}
HIT_TOLERANCE = 7  # screen pixels
MIN_SIZE = 4  # screen pixels; smaller drags are treated as accidental clicks
SAVE_DELAY_MS = 400


class ReplaceDrawing(QUndoCommand):
    """Covers add (before=None), delete (after=None) and edit, using dict snapshots."""

    def __init__(self, layer: AnnotationLayer, drawing_id: str, before, after, text: str):
        super().__init__(text)
        self.layer, self.drawing_id, self.before, self.after = layer, drawing_id, before, after

    def redo(self) -> None:
        self.layer._apply(self.drawing_id, self.after)

    def undo(self) -> None:
        self.layer._apply(self.drawing_id, self.before)


@dataclass
class _Drag:
    drawing: Drawing
    before: dict
    handle: int | None  # index of the dragged point; None moves the whole drawing
    last: QPointF


class AnnotationLayer(QObject):
    """Owns one clip's drawings, their scene items and undo history.

    Mouse input arrives from the PlayerView in scene (video pixel) coordinates; each
    handler returns True if it used the event, so the view can pan otherwise.
    Changes are saved to the clip's sidecar file shortly after they happen.
    """

    changed = Signal()
    selection_changed = Signal()
    tool_changed = Signal(str)
    context_menu_requested = Signal(str, QPoint)  # drawing id, global position
    save_failed = Signal(str)

    def __init__(self, view: QGraphicsView, video_path: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.view = view
        self.video_path = Path(video_path)
        self.undo_stack = QUndoStack(self)
        self.items: dict[str, DrawingItem] = {}
        self.tool = "select"
        self.color = "#ff3b30"
        self.width = 3.0
        self.frame = 0
        self.selected_id: str | None = None
        self._drag: _Drag | None = None
        self._creating: DrawingItem | None = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self.save)

        self.load_error: str | None = None
        try:
            self.annotations = load_annotations(self.video_path)
        except Exception as exc:  # corrupt or unreadable: keep a copy, start empty
            self.annotations = Annotations()
            backup = _free_backup_path(sidecar_path(self.video_path))
            sidecar_path(self.video_path).replace(backup)
            self.load_error = f"Could not read saved drawings ({exc}); moved to {backup.name}"
            log.warning(self.load_error)
        for drawing in self.annotations.drawings:
            self._add_item(drawing)

    # --- lifecycle and persistence -------------------------------------------------------

    def close(self) -> None:
        """Save pending changes and remove all items from the scene."""
        self.cancel_creation()
        if self._save_timer.isActive():
            self._save_timer.stop()
            self.save()
        for item in self.items.values():
            self.view.scene().removeItem(item)
        self.items.clear()

    def save(self) -> None:
        try:
            save_annotations(self.video_path, self.annotations)
        except OSError as exc:
            log.exception("Saving drawings failed")
            self.save_failed.emit(f"Could not save drawings: {exc}")

    # --- model changes (all go through the undo stack) -----------------------------------

    def _apply(self, drawing_id: str, snapshot: dict | None) -> None:
        existing = self.annotations.get(drawing_id)
        if snapshot is None:
            if existing is not None:
                self.annotations.drawings.remove(existing)
                self.view.scene().removeItem(self.items.pop(drawing_id))
                if self.selected_id == drawing_id:
                    self.select(None)
        elif existing is not None:
            vars(existing).update(vars(Drawing.from_dict(snapshot)))
            self._refresh(self.items[drawing_id])
        else:
            drawing = Drawing.from_dict(snapshot)
            self.annotations.drawings.append(drawing)
            self._add_item(drawing)
        self._save_timer.start()
        self.changed.emit()

    def add(self, drawing: Drawing) -> None:
        self.undo_stack.push(
            ReplaceDrawing(self, drawing.id, None, drawing.to_dict(), f"Add {drawing.kind}")
        )
        self.select(drawing.id)

    def delete_selected(self) -> None:
        drawing = self.selected()
        if drawing:
            self.undo_stack.push(
                ReplaceDrawing(self, drawing.id, drawing.to_dict(), None, f"Delete {drawing.kind}")
            )

    def _commit_edit(self, drawing: Drawing, before: dict, text: str = "Edit drawing") -> None:
        after = drawing.to_dict()
        if after != before:
            self.undo_stack.push(ReplaceDrawing(self, drawing.id, before, after, text))

    def set_style(self, color: str | None = None, width: float | None = None) -> None:
        """Set the style for new drawings, and apply it to the selected drawing."""
        self.color = color or self.color
        self.width = width or self.width
        drawing = self.selected()
        if drawing:
            before = drawing.to_dict()
            drawing.color = color or drawing.color
            drawing.width = width or drawing.width
            self._commit_edit(drawing, before, "Change style")

    def set_visible_range(self, start: int | None, end: int | None) -> None:
        drawing = self.selected()
        if drawing:
            before = drawing.to_dict()
            drawing.start, drawing.end = start, end
            self._commit_edit(drawing, before, "Change visibility")

    def edit_text(self, drawing: Drawing) -> None:
        text, ok = QInputDialog.getText(self.view, "Edit text", "Text:", text=drawing.text)
        if ok and text.strip():
            before = drawing.to_dict()
            drawing.text = text.strip()
            self._commit_edit(drawing, before, "Edit text")

    # --- items, frames and selection -----------------------------------------------------

    def _add_item(self, drawing: Drawing) -> DrawingItem:
        item = DrawingItem(drawing)
        self.view.scene().addItem(item)
        self.items[drawing.id] = item
        self._refresh(item)
        return item

    def _refresh(self, item: DrawingItem) -> None:
        opacity = item.drawing.opacity_at(self.frame)
        item.setOpacity(opacity)
        item.setVisible(opacity > 0)
        item.update()

    def set_frame(self, index: int) -> None:
        if index == self.frame:
            return
        self.frame = index
        if self._creating and self._creating.drawing.frame != index:
            self.cancel_creation()
        for item in self.items.values():
            self._refresh(item)
        selected = self.selected()
        if selected and not selected.editable_at(index):
            self.select(None)

    def selected(self) -> Drawing | None:
        return self.annotations.get(self.selected_id) if self.selected_id else None

    def select(self, drawing_id: str | None) -> None:
        if drawing_id == self.selected_id:
            return
        if self.selected_id in self.items:
            self.items[self.selected_id].set_selected(False)
        self.selected_id = drawing_id
        if drawing_id in self.items:
            self.items[drawing_id].set_selected(True)
        self.selection_changed.emit()

    def set_tool(self, tool: str) -> None:
        if tool not in TOOLS:
            raise ValueError(tool)
        self.cancel_creation()
        self.tool = tool
        cursor = Qt.CursorShape.ArrowCursor if tool == "select" else Qt.CursorShape.CrossCursor
        self.view.viewport().setCursor(cursor)
        self.tool_changed.emit(tool)

    def cancel_creation(self) -> None:
        if self._creating is not None:
            self.view.scene().removeItem(self._creating)
            self._creating = None

    def escape(self) -> None:
        """Esc: abandon the drawing in progress, else deselect, else go back to Select."""
        if self._creating is not None:
            self.cancel_creation()
        elif self.selected_id is not None:
            self.select(None)
        else:
            self.set_tool("select")

    # --- hit testing ---------------------------------------------------------------------

    def _scale(self) -> float:
        return self.view.transform().m11() or 1.0

    def hit(self, pos: QPointF) -> Drawing | None:
        """Topmost editable drawing under ``pos`` (scene coordinates)."""
        tolerance = HIT_TOLERANCE / self._scale()
        p = (pos.x(), pos.y())
        best, best_distance = None, math.inf
        for drawing in reversed(self.annotations.drawings):
            if not drawing.editable_at(self.frame):
                continue
            if drawing.kind == "text":
                distance = 0.0 if text_box(drawing, self._scale()).contains(pos) else math.inf
            else:
                distance = distance_to(drawing, p)
            if distance <= tolerance and distance < best_distance:
                best, best_distance = drawing, distance
        return best

    def _handle_at(self, drawing: Drawing, pos: QPointF) -> int | None:
        if drawing.kind not in HANDLE_KINDS:
            return None
        reach = (HANDLE_SIZE / 2 + 3) / self._scale()
        for i, (x, y) in enumerate(drawing.points):
            if abs(pos.x() - x) <= reach and abs(pos.y() - y) <= reach:
                return i
        return None

    # --- mouse input (scene coordinates) -------------------------------------------------

    def press(self, pos: QPointF, button, modifiers, global_pos: QPoint) -> bool:
        if button == Qt.MouseButton.RightButton:
            drawing = self.hit(pos)
            if drawing is None:
                return False
            self.select(drawing.id)
            self.context_menu_requested.emit(drawing.id, global_pos)
            return True
        if button != Qt.MouseButton.LeftButton:
            return False

        if self._creating is not None and self._creating.drawing.kind == "angle":
            self._angle_click(pos)
            return True
        selected = self.selected()
        if selected is not None:
            handle = self._handle_at(selected, pos)
            if handle is not None:
                self._drag = _Drag(selected, selected.to_dict(), handle, pos)
                return True

        if self.tool == "select":
            drawing = self.hit(pos)
            self.select(drawing.id if drawing else None)
            if drawing is None:
                return False  # let the view pan
            self._drag = _Drag(drawing, drawing.to_dict(), None, pos)
            return True
        if self.tool == "text":
            text, ok = QInputDialog.getText(self.view, "Add text", "Text:")
            if ok and text.strip():
                self.add(self._new("text", [pos], text=text.strip()))
            return True

        points = [pos] if self.tool == "freehand" else [pos, pos]
        self._creating = DrawingItem(self._new(self.tool, points))
        self.view.scene().addItem(self._creating)
        return True

    def move(self, pos: QPointF, buttons, modifiers) -> bool:
        snap = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if self._drag is not None:
            drag = self._drag
            drawing = drag.drawing
            if drag.handle is None:
                drawing.move_by(pos.x() - drag.last.x(), pos.y() - drag.last.y())
                drag.last = pos
            else:
                p = (pos.x(), pos.y())
                if snap and drawing.kind in ("line", "arrow"):
                    p = snap_direction(drawing.points[1 - drag.handle], p)
                drawing.points[drag.handle] = p
            self.items[drawing.id].update()
            return True
        if self._creating is not None:
            drawing = self._creating.drawing
            p = (pos.x(), pos.y())
            if drawing.kind == "freehand":
                far_enough = math.dist(p, drawing.points[-1]) * self._scale() >= 2
                if buttons & Qt.MouseButton.LeftButton and far_enough:
                    drawing.points.append(p)
            else:
                if snap and drawing.kind in ("line", "arrow"):
                    p = snap_direction(drawing.points[0], p)
                drawing.points[-1] = p
            self._creating.update()
            return True
        return False

    def release(self, pos: QPointF, button, modifiers) -> bool:
        if button != Qt.MouseButton.LeftButton:
            return False
        if self._drag is not None or self._creating is not None:
            # Final position, with the modifiers held at release (Shift pressed late).
            self.move(pos, Qt.MouseButton.LeftButton, modifiers)
        if self._drag is not None:
            drag, self._drag = self._drag, None
            self._commit_edit(
                drag.drawing, drag.before, "Move" if drag.handle is None else "Reshape"
            )
            return True
        if self._creating is not None and self._creating.drawing.kind != "angle":
            item, self._creating = self._creating, None
            self.view.scene().removeItem(item)
            if self._size_on_screen(item.drawing) >= MIN_SIZE:
                self.add(item.drawing)
            return True
        return self._creating is not None

    def double_click(self, pos: QPointF, button, modifiers, global_pos: QPoint) -> bool:
        if button == Qt.MouseButton.LeftButton and self._creating is None:
            drawing = self.hit(pos)
            if drawing is not None and drawing.kind == "text":
                self.select(drawing.id)
                self.edit_text(drawing)
                return True
            if self.tool == "select":
                return False  # the view fits to the window
        # A quick second click arrives as a double-click: treat it as a press.
        return self.press(pos, button, modifiers, global_pos)

    def _angle_click(self, pos: QPointF) -> None:
        drawing = self._creating.drawing
        drawing.points[-1] = (pos.x(), pos.y())
        if len(drawing.points) == 2:
            drawing.points.append((pos.x(), pos.y()))  # second arm follows the mouse
            self._creating.update()
            return
        item, self._creating = self._creating, None
        self.view.scene().removeItem(item)
        if self._size_on_screen(drawing) >= MIN_SIZE:
            self.add(drawing)

    def _new(self, kind: str, points: list[QPointF], text: str = "") -> Drawing:
        return Drawing(
            kind=kind,
            points=[(p.x(), p.y()) for p in points],
            frame=self.frame,
            start=self.frame,
            end=self.frame,
            color=self.color,
            width=self.width,
            text=text,
        )

    def _size_on_screen(self, drawing: Drawing) -> float:
        xs = [x for x, _ in drawing.points]
        ys = [y for _, y in drawing.points]
        return max(max(xs) - min(xs), max(ys) - min(ys)) * self._scale()


def _free_backup_path(path: Path) -> Path:
    candidate = path.with_name(path.name + ".bak")
    n = 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.name}.bak{n}")
    return candidate
