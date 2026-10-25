"""The tracked skeleton on top of the video, and picking the skier to track."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene

from skianalys.core.pose.processing import RELIABLE_SCORE, Pose
from skianalys.core.pose.skeleton import (
    LEFT_BONES,
    LEFT_JOINTS,
    RIGHT_BONES,
    RIGHT_JOINTS,
    TORSO_BONES,
)

LEFT_COLOR = QColor("#29b6f6")  # left limbs blue, right limbs orange: swaps are easy to see
RIGHT_COLOR = QColor("#ff7043")
TORSO_COLOR = QColor("#ffffff")
OUTLINE = QColor(0, 0, 0, 130)
EVERYWHERE = QRectF(-1e6, -1e6, 2e6, 2e6)

# Full-size lines and joints from this on-screen body height (pixels) upwards; a smaller
# skier gets a proportionally finer skeleton, so it doesn't hide the body.
FULL_SIZE_HEIGHT = 200
MIN_SCALE = 0.4
LINE_WIDTH, OUTLINE_WIDTH, JOINT_RADIUS = 2.5, 5.0, 3.5


def skeleton_scale(points: list[QPointF]) -> float:
    """How big to draw the skeleton (MIN_SCALE..1), from the body's height on screen."""
    if len(points) < 2:
        return 1.0
    ys = [p.y() for p in points]
    return min(max((max(ys) - min(ys)) / FULL_SIZE_HEIGHT, MIN_SCALE), 1.0)


class SkeletonItem(QGraphicsItem):
    """One frame's skeleton. Lines are drawn in screen pixels, finer for a skier who is
    small on screen (see skeleton_scale); unsure joints are drawn dashed and faint."""

    def __init__(self) -> None:
        super().__init__()
        self.keypoints: np.ndarray | None = None
        self.scores: np.ndarray | None = None
        self.setZValue(8)  # under the drawings (10)

    def boundingRect(self) -> QRectF:
        return EVERYWHERE

    def set_pose(self, keypoints: np.ndarray | None, scores: np.ndarray | None) -> None:
        self.keypoints, self.scores = keypoints, scores
        self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if self.keypoints is None:
            return
        transform = painter.worldTransform()
        pts = [transform.map(QPointF(float(x), float(y))) for x, y in self.keypoints]
        ok = [not np.isnan(x) for x, _ in self.keypoints]
        sure = [s >= RELIABLE_SCORE for s in self.scores]
        scale = skeleton_scale([p for p, good in zip(pts, ok, strict=True) if good])
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for bones, color in (
            (TORSO_BONES, TORSO_COLOR),
            (LEFT_BONES, LEFT_COLOR),
            (RIGHT_BONES, RIGHT_COLOR),
        ):
            for a, b in bones:
                if not (ok[a] and ok[b]):
                    continue
                confident = sure[a] and sure[b]
                for pen_color, width in ((OUTLINE, OUTLINE_WIDTH), (color, LINE_WIDTH)):
                    width *= scale
                    pen = QPen(pen_color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                    if not confident:
                        pen.setStyle(Qt.PenStyle.DashLine)
                        c = QColor(pen_color)
                        c.setAlphaF(c.alphaF() * 0.5)
                        pen.setColor(c)
                    painter.setPen(pen)
                    painter.drawLine(pts[a], pts[b])
        painter.setPen(QPen(OUTLINE, 1.5 * scale))
        radius = JOINT_RADIUS * scale
        for j, p in enumerate(pts):
            if not ok[j] or j in (1, 2, 3, 4):  # eyes and ears add clutter
                continue
            color = (
                LEFT_COLOR
                if j in LEFT_JOINTS
                else RIGHT_COLOR
                if j in RIGHT_JOINTS
                else TORSO_COLOR
            )
            if not sure[j]:
                color = QColor(color)
                color.setAlphaF(0.4)
            painter.setBrush(color)
            painter.drawEllipse(p, radius, radius)
        painter.restore()


class PoseOverlay:
    """Shows a clip's processed pose frame by frame (optionally inside a parent item)."""

    def __init__(self, scene: QGraphicsScene, parent: QGraphicsItem | None = None) -> None:
        self.item = SkeletonItem()
        if parent is not None:
            self.item.setParentItem(parent)
        else:
            scene.addItem(self.item)
        self.pose: Pose | None = None
        self.visible = True
        self.frame = 0

    def set_pose(self, pose: Pose | None) -> None:
        self.pose = pose
        self.set_frame(self.frame)

    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        self.set_frame(self.frame)

    def set_frame(self, index: int) -> None:
        self.frame = index
        pose = self.pose
        if pose is None or not self.visible or not 0 <= index < len(pose):
            self.item.set_pose(None, None)
            self.item.setVisible(False)
            return
        self.item.setVisible(True)
        self.item.set_pose(pose.keypoints[index], pose.scores[index])

    def remove(self) -> None:
        if self.item.scene() is not None:
            self.item.scene().removeItem(self.item)


class PickHandler:
    """View input handler while choosing the skier: a left click picks the point."""

    tool = "pick"

    def __init__(self, on_pick, on_cancel) -> None:
        self.on_pick, self.on_cancel = on_pick, on_cancel

    def press(self, pos, button, modifiers, global_pos) -> bool:
        if button == Qt.MouseButton.LeftButton:
            self.on_pick(pos)
            return True
        if button == Qt.MouseButton.RightButton:
            self.on_cancel()
            return True
        return False

    def move(self, pos, buttons, modifiers) -> bool:
        return False

    def release(self, pos, button, modifiers) -> bool:
        return button == Qt.MouseButton.LeftButton

    def double_click(self, pos, button, modifiers, global_pos) -> bool:
        return True
