"""Run B laid over run A with the gates locked together (the side-by-side page's Overlay
view). The alignment is measured in the background (ui.align_job); this module shows it:
B's skier cut out on A's video (the ghost), or B's whole frame see-through on top."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem

from skianalys.core.video.ghost import ghost_cutout
from skianalys.core.video.registration import (
    Alignment,
    Tie,
    load_alignment,
    overlay_path,
    tie_from_pins,
)
from skianalys.ui.align_job import AlignJob, AlignRequest, RunInput
from skianalys.ui.player_widget import FrameItem, qtransform

log = logging.getLogger(__name__)

MODES = ("Ghost skier", "See-through")
GHOST, SEE_THROUGH = MODES
RESYNC_SECONDS = 0.25  # a sync moved further than this lines the runs up again
RESYNC_DELAY_MS = 800  # ...once the sync has stopped changing for this long
GOOD_PX = 2.0  # typical patch misfit up to this: "gates locked"


class AlignmentState:
    IDLE, BUSY, PREVIEW, READY, FAILED = "idle", "busy", "preview", "ready", "failed"


class RunOverlay(QObject):
    """Shows B over A in A's view through ``item`` (a FrameItem in A's scene whose local
    coordinates are B's frame pixels: B's skeleton and ski path are its children).

    ``status_changed(text, kind)``: kind is "ok", "busy" or "warn"."""

    status_changed = Signal(str, str)

    def __init__(self, item: FrameItem, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.item = item
        self.active = False
        self.mode = GHOST
        self.opacity = {GHOST: 1.0, SEE_THROUGH: 0.5}
        self.whole_frame = False  # the check: B's whole frame, opaque, over A
        self.alignment: Alignment | None = None
        self.state = AlignmentState.IDLE
        self.error = ""
        self.job: AlignJob | None = None
        self.runs: tuple[RunInput, RunInput] | None = None
        self.fps = 25.0
        self.pose_b = None  # processed pose of B (keypoints, scores) for the cut-out
        self.pins: list[Tie] = []
        self.offsets: tuple[float, float] | None = None
        self._failed_at: tuple[float, float] | None = None
        self._progress = ("", 0, 0)
        self._frame_a: tuple[int, np.ndarray] | None = None
        self._frame_b: tuple[int, np.ndarray] | None = None
        self._resync = QTimer(self)
        self._resync.setSingleShot(True)
        self._resync.setInterval(RESYNC_DELAY_MS)
        self._resync.timeout.connect(self._ensure_alignment)

    # --- inputs --------------------------------------------------------------------------

    def set_runs(self, path_a: Path, times_a, path_b: Path, times_b, fps: float, pose_b) -> None:
        """New videos: forget the old alignment, read a saved one if there is one."""
        self._stop_job()
        self.runs = (RunInput.load(path_a, times_a), RunInput.load(path_b, times_b))
        self.fps = fps or 25.0
        self.pose_b = pose_b
        self.alignment, self.state, self.error = None, AlignmentState.IDLE, ""
        self.pins = []
        self._frame_a = self._frame_b = None
        try:
            saved = load_alignment(overlay_path(path_a, path_b))
        except Exception:
            log.exception("Could not read the saved overlay for %s", path_a)
            saved = None
        same_clips = saved is not None and (len(saved.camera_a), len(saved.camera_b)) == (
            len(times_a),
            len(times_b),
        )
        if same_clips:  # made for these two videos (maybe at another sync)
            self.alignment, self.state = saved, AlignmentState.READY
            self.pins = [t for t in saved.ties if t.pinned]
        self._compose()
        self.report()

    def clear_runs(self) -> None:
        self._stop_job()
        self.runs = None
        self.alignment, self.state = None, AlignmentState.IDLE
        self.item.clear()

    def set_sync(self, offsets: tuple[float, float]) -> None:
        """Each clip's time at the sync point (SyncedPair.offset)."""
        self.offsets = tuple(map(float, offsets))
        if self.active:
            self._resync.start()

    def set_active(self, active: bool) -> None:
        self.active = active
        if active:
            self._ensure_alignment()
            self._compose()
        self.report()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._compose()
        self.report()

    def set_opacity(self, opacity: float) -> None:
        self.opacity[self.mode] = opacity
        self._compose()

    def set_whole_frame(self, whole: bool) -> None:
        self.whole_frame = whole
        self._compose()

    def frame_a(self, index: int, image: np.ndarray) -> None:
        self._frame_a = (index, image)
        if self.active and self.mode == GHOST and not self.whole_frame:
            self._compose()  # the cut-out compares B with A's frame
        elif self.active:
            self._place()

    def frame_b(self, index: int, image: np.ndarray) -> None:
        self._frame_b = (index, image)
        if self.active:
            self._compose()

    # --- pins ----------------------------------------------------------------------------

    def add_pin(self, a: int, b: int, points_a, points_b) -> None:
        """The coach's matching points in A's frame ``a`` and B's frame ``b``."""
        tie = Tie(a, b, tie_from_pins(points_a, points_b), True, list(points_a), list(points_b))
        self.pins = [p for p in self.pins if p.a != a] + [tie]
        self.realign()

    def clear_pins(self) -> None:
        self.pins = []
        self.realign()

    def realign(self) -> None:
        """Line the runs up again, now."""
        self.alignment = None
        self._ensure_alignment(force=True)

    # --- the alignment job ---------------------------------------------------------------

    def _near(self, offsets) -> bool:
        """Whether ``offsets`` are (about) the sync the page has now."""
        return (
            offsets is not None
            and max(abs(x - y) for x, y in zip(offsets, self.offsets, strict=True))
            <= RESYNC_SECONDS
        )

    def _ensure_alignment(self, force: bool = False) -> None:
        """Start lining the runs up, unless that's done (or under way) for this sync."""
        if self.runs is None or self.offsets is None:
            return
        if not force:
            if not self.active:
                return
            if self.job is not None:
                if self._near(self.job.request.offsets):
                    return
            elif self.state == AlignmentState.FAILED:
                if self._near(self._failed_at):
                    return  # don't retry the same failing sync over and over
            elif self.alignment is not None and self._near(self.alignment.offsets):
                return
        self._stop_job()
        run_a, run_b = self.runs
        request = AlignRequest(run_a, run_b, self.offsets, self.fps, list(self.pins))
        self.job = job = AlignJob(request, self)
        job.progress.connect(self._on_progress)
        job.preview.connect(self._on_preview)
        job.succeeded.connect(self._on_done)
        job.failed.connect(self._on_failed)
        job.finished.connect(job.deleteLater)
        self.state, self.error = AlignmentState.BUSY, ""
        self._progress = ("Lining up gates", 0, 0)
        job.start()
        self.report()

    def _stop_job(self) -> None:
        self._resync.stop()
        job, self.job = self.job, None
        if job is not None:
            for signal in (job.progress, job.preview, job.succeeded, job.failed):
                signal.disconnect()
            job.cancel()
            job.wait()

    def _from_current_job(self) -> bool:
        return self.sender() is self.job

    def _on_progress(self, text: str, done: int, total: int) -> None:
        if self._from_current_job():
            self._progress = (text, done, total)
            self.report()

    def _on_preview(self, alignment: Alignment) -> None:
        if self._from_current_job() and self.state == AlignmentState.BUSY:
            self.alignment = alignment
            self._compose()

    def _on_done(self, alignment: Alignment) -> None:
        if not self._from_current_job():
            return
        self.job = None
        self.alignment, self.state = alignment, AlignmentState.READY
        self.pins = [t for t in alignment.ties if t.pinned]
        self._compose()
        self.report()

    def _on_failed(self, message: str) -> None:
        if not self._from_current_job():
            return
        job, self.job = self.job, None
        if message:
            self.state, self.error = AlignmentState.FAILED, message
            self._failed_at = job.request.offsets
            if self.alignment is not None and not self.alignment.measured.any():
                self.alignment = None  # only a preview: don't show it as if aligned
        else:
            self.state = AlignmentState.READY if self.alignment else AlignmentState.IDLE
        self._compose()
        self.report()

    def shutdown(self) -> None:
        self._stop_job()

    # --- showing -------------------------------------------------------------------------

    def display(self) -> np.ndarray | None:
        """B's frame -> A's frame, for the frames shown now."""
        if self.alignment is None or self._frame_a is None or self._frame_b is None:
            return None
        return self.alignment.display(self._frame_a[0], self._frame_b[0])

    def _place(self) -> None:
        m = self.display()
        if m is None:
            self.item.setVisible(False)
            return
        self.item.setPos(0, 0)
        self.item.setScale(1.0)
        self.item.setTransform(qtransform(m))
        self.item.setVisible(self.active)

    def _compose(self) -> None:
        """Put B's picture (whole frame or cut-out) on the overlay item."""
        if not self.active or self._frame_b is None:
            return
        m = self.display()
        if m is None:
            self.item.setVisible(False)
            return
        b_index, b_image = self._frame_b
        whole = self.whole_frame or self.mode == SEE_THROUGH
        if whole:
            self.item.set_image(b_image)
            self.item.setOpacity(1.0 if self.whole_frame else self.opacity[SEE_THROUGH])
        else:
            cut = None
            a_index, a_image = self._frame_a
            box_b = self._box(1, b_index)
            if box_b is not None:
                keypoints = scores = None
                if self.pose_b is not None and b_index < len(self.pose_b):
                    keypoints = self.pose_b.keypoints[b_index]
                    scores = self.pose_b.scores[b_index]
                cut = ghost_cutout(
                    b_image, a_image, m, box_b, keypoints, scores, self._box(0, a_index)
                )
            if cut is None:
                self.item.clear()
            else:
                image, x0, y0 = cut
                self.item.set_image(image, (x0, y0), alpha=True)
            self.item.setOpacity(self.opacity[GHOST])
        self._place()

    def _box(self, i: int, index: int):
        if self.runs is None:
            return None
        boxes = self.runs[i].boxes
        if boxes is None or not 0 <= index < len(boxes) or np.isnan(boxes[index]).any():
            return None
        return boxes[index]

    @property
    def ghost_available(self) -> bool:
        return self.runs is not None and self.runs[1].boxes is not None

    def status(self) -> tuple[str, str]:
        if self.runs is None:
            return "", "ok"
        if self.state == AlignmentState.BUSY:
            text, done, total = self._progress
            percent = f" {100 * done // total} %" if total else ""
            return f"{text}…{percent}", "busy"
        if self.state == AlignmentState.FAILED:
            return f"Gates not lined up: {self.error}", "warn"
        if self.alignment is None:
            return "", "ok"
        if self.mode == GHOST and not self.whole_frame and not self.ghost_available:
            return "Track B's skier for the ghost (or use See-through)", "warn"
        a = self._frame_a[0] if self._frame_a is not None else None
        accuracy = self.alignment.accuracy(a) if a is not None else None
        if accuracy is None:
            return "Gates only estimated here (no match): check them with X", "warn"
        if accuracy > GOOD_PX:
            return f"Gates lined up ±{accuracy:.1f} px: check them with X", "warn"
        return f"Gates locked ±{accuracy:.1f} px", "ok"

    def report(self) -> None:
        self.status_changed.emit(*self.status())


# --- pinning gates by hand ----------------------------------------------------------------


class PinMarks(QGraphicsItem):
    """Numbered crosshairs on the points pinned in one view."""

    def __init__(self, colour: QColor) -> None:
        super().__init__()
        self.points: list[QPointF] = []
        self.colour = colour
        self.setZValue(50)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, False)

    def set_points(self, points: list[QPointF]) -> None:
        self.prepareGeometryChange()
        self.points = list(points)
        self.update()

    def boundingRect(self) -> QRectF:
        if not self.points:
            return QRectF()
        xs = [p.x() for p in self.points]
        ys = [p.y() for p in self.points]
        return QRectF(min(xs) - 60, min(ys) - 60, max(xs) - min(xs) + 120, max(ys) - min(ys) + 120)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        scale = painter.worldTransform().m11() or 1.0
        size = 12 / scale  # the same size on screen at any zoom
        pen = QPen(self.colour, 2 / scale)
        painter.setPen(pen)
        font = QFont()
        font.setPointSizeF(max(10 / scale, 1))
        font.setBold(True)
        painter.setFont(font)
        for n, p in enumerate(self.points, 1):
            painter.drawLine(QPointF(p.x() - size, p.y()), QPointF(p.x() - size / 3, p.y()))
            painter.drawLine(QPointF(p.x() + size / 3, p.y()), QPointF(p.x() + size, p.y()))
            painter.drawLine(QPointF(p.x(), p.y() - size), QPointF(p.x(), p.y() - size / 3))
            painter.drawLine(QPointF(p.x(), p.y() + size / 3), QPointF(p.x(), p.y() + size))
            painter.drawText(QPointF(p.x() + size * 0.6, p.y() - size * 0.6), str(n))


class PinPicker:
    """Input handler for one view while pinning: a left click adds a point, a right
    click takes the last one back. Everything else pans and zooms as usual."""

    tool = "pin"

    def __init__(self, session: PinSession, i: int) -> None:
        self.session, self.i = session, i

    def press(self, pos, button, modifiers, global_pos) -> bool:
        if button == Qt.MouseButton.LeftButton and modifiers == Qt.KeyboardModifier.NoModifier:
            return self.session.add(self.i, pos)
        if button == Qt.MouseButton.RightButton:
            self.session.undo(self.i)
            return True
        return False

    def move(self, pos, buttons, modifiers) -> bool:
        return False

    def release(self, pos, button, modifiers) -> bool:
        return False

    def double_click(self, pos, button, modifiers, global_pos) -> bool:
        return True  # not "fit to window" in the middle of pinning


class PinSession(QObject):
    """Matching points in A's and B's views: click a gate base in A, then the same one in
    B, and so on. ``changed`` after every click."""

    changed = Signal()

    def __init__(self, views, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.views = views
        self.points: tuple[list[QPointF], list[QPointF]] = ([], [])
        colours = (QColor("#ffd60a"), QColor("#ffd60a"))
        self.marks = tuple(PinMarks(c) for c in colours)
        self._handlers = []
        for i, view in enumerate(views):
            view.scene().addItem(self.marks[i])
            self._handlers.append(view.input_handler)
            view.input_handler = PinPicker(self, i)
            view.viewport().setCursor(Qt.CursorShape.CrossCursor)

    @property
    def pairs(self) -> int:
        return min(len(p) for p in self.points)

    @property
    def next_view(self) -> int:
        """Which view takes the next click: A, then B."""
        return 0 if len(self.points[0]) <= len(self.points[1]) else 1

    def add(self, i: int, pos: QPointF) -> bool:
        if i != self.next_view:
            return False  # the other video's turn
        self.points[i].append(QPointF(pos))
        self.marks[i].set_points(self.points[i])
        self.changed.emit()
        return True

    def undo(self, i: int) -> None:
        last = 1 if len(self.points[1]) == len(self.points[0]) and self.points[1] else 0
        if self.points[last]:
            self.points[last].pop()
            self.marks[last].set_points(self.points[last])
            self.changed.emit()

    def result(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        n = self.pairs
        return tuple([(p.x(), p.y()) for p in pts[:n]] for pts in self.points)

    def instructions(self) -> str:
        n = self.pairs
        role = "A" if self.next_view == 0 else "B"
        what = (
            "a gate base (where a pole meets the snow)"
            if self.next_view == 0
            else (f"the same point ({len(self.points[1]) + 1}) in B")
        )
        done = f" · {n} pinned: press Pin gates again to use them" if n >= 2 else ""
        return f"Click {what} in {role}. Right-click takes the last point back{done}"

    def close(self) -> None:
        for i, view in enumerate(self.views):
            view.scene().removeItem(self.marks[i])
            view.input_handler = self._handlers[i]
            view.viewport().unsetCursor()
