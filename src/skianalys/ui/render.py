"""Drawing frames with their overlays off screen: for snapshots and video export."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QGraphicsScene

from skianalys.core.analysis.metrics import Metrics
from skianalys.core.analysis.turns import Turn
from skianalys.core.clipdata import ClipData
from skianalys.core.pose.follow import typical_height
from skianalys.core.pose.processing import Pose
from skianalys.core.video import ClipInfo
from skianalys.ui.annotations.items import DrawingSet
from skianalys.ui.player_widget import FrameItem
from skianalys.ui.pose_view import PoseOverlay, SkiPathOverlay
from skianalys.ui.timeline import format_time


def even_size(width: float, height: float) -> tuple[int, int]:
    """H.264 (4:2:0) needs even dimensions."""
    return max(2, int(width) // 2 * 2), max(2, int(height) // 2 * 2)


def qimage_to_bgra(image: QImage) -> np.ndarray:
    """Copy of an RGB32 QImage as a (H, W, 4) BGRA array (its byte order on Windows)."""
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    w, h = image.width(), image.height()
    buffer = np.frombuffer(image.constBits(), np.uint8, count=image.sizeInBytes())
    return buffer.reshape(h, image.bytesPerLine() // 4, 4)[:, :w].copy()


class FrameRenderer:
    """A private scene with the frame, the clip's drawings and skeleton, rendered to an
    image of any size. Line widths and labels are in output pixels, like on screen."""

    def __init__(
        self,
        info: ClipInfo,
        data: ClipData,
        pose: Pose | None = None,
        metrics: Metrics | None = None,
        turns: list[Turn] | None = None,
        drawings: bool = True,
        skeleton: bool = True,
        caption: bool = True,
        ski_path=None,  # a core.pose.ski_path.SkiPath to draw, or None
        ski_mode: str = "trail",
    ) -> None:
        self.info, self.data, self.metrics, self.pose = info, data, metrics, pose
        self.turns = turns or []
        self.caption = caption
        self.scene = QGraphicsScene()
        self.scene.setSceneRect(0, 0, info.width, info.height)
        self.frame_item = FrameItem()
        self.scene.addItem(self.frame_item)
        self.drawings = DrawingSet(self.scene, data.drawings) if drawings else None
        self.skeleton = PoseOverlay(self.scene) if skeleton and pose is not None else None
        if self.skeleton:
            self.skeleton.set_pose(pose)
        self.ski = None
        if ski_path is not None:
            self.ski = SkiPathOverlay(self.scene)
            self.ski.set_path(ski_path, typical_height(pose) if pose is not None else None)
            self.ski.set_mode(ski_mode)
            self.ski.set_visible(True)

    def render(
        self,
        index: int,
        frame: np.ndarray,
        size: tuple[int, int] | None = None,
        source: tuple[float, float, float, float] | None = None,
    ) -> QImage:
        """Frame ``index`` (its decoded image ``frame``, RGB or BGRA) with overlays.
        ``source`` (x, y, width, height in video pixels) renders just that part, zoomed."""
        width, height = size or (self.info.width, self.info.height)
        self.frame_item.set_image(frame)
        if self.drawings:
            self.drawings.set_frame(index)
        if self.skeleton:
            self.skeleton.set_frame(index)
        if self.ski:
            self.ski.set_frame(index)
        out = QImage(width, height, QImage.Format.Format_RGB32)
        out.fill(Qt.GlobalColor.black)
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = QRectF(0, 0, width, height)
        area = QRectF(*source) if source else self.scene.sceneRect()
        self.scene.render(painter, target, area, Qt.AspectRatioMode.KeepAspectRatio)
        if self.caption:
            self._caption(painter, index, height)
        painter.end()
        return out

    def caption_lines(self, index: int) -> list[str]:
        run = self.data.run
        title = " · ".join(
            part
            for part in (
                run.display_name(),
                " ".join(p for p in (run.date, run.discipline, run.place) if p),
            )
            if part
        )
        lines = [title] if title else []
        details = [format_time(self.info.time_of(index), 2)]
        for number, turn in enumerate(self.turns, start=1):
            if turn.start <= index <= turn.end:
                details.append(f"turn {number} ({turn.side})")
        if self.metrics is not None:
            for name, values in (
                ("inclination", self.metrics.inclination),
                ("angulation", self.metrics.angulation),
            ):
                if not np.isnan(values[index]):
                    details.append(f"{name} {values[index]:.0f}°")
        lines.append("  ·  ".join(details))
        return lines

    def _caption(self, painter: QPainter, index: int, height: int) -> None:
        font = QFont()
        font.setPixelSize(max(12, height // 40))
        font.setBold(True)
        painter.setFont(font)
        metrics = QFontMetricsF(font)
        lines = self.caption_lines(index)
        pad = font.pixelSize() * 0.5
        width = max(metrics.horizontalAdvance(line) for line in lines) + 2 * pad
        box = QRectF(pad, pad, width, metrics.height() * len(lines) + 2 * pad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 150))
        painter.drawRoundedRect(box, pad, pad)
        painter.setPen(QColor(255, 255, 255))
        for i, line in enumerate(lines):
            y = box.top() + pad + i * metrics.height()
            painter.drawText(QRectF(box.left() + pad, y, width, metrics.height()), line)
