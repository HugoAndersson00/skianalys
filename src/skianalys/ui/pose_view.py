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


BOUNDS_PAD = 80.0  # item px around the points: room for line widths and joint marks


def _bounds(points: np.ndarray | None) -> QRectF:
    """A rect around the finite ``points`` (N, 2), padded. A finite rect, not
    EVERYWHERE: inside the overlay these items go through a perspective transform, and
    a huge rect pushed through one wraps past infinity and gets culled."""
    if points is None or not len(points):
        return QRectF()
    points = np.asarray(points, float).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return QRectF()
    (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
    return QRectF(
        x0 - BOUNDS_PAD, y0 - BOUNDS_PAD, x1 - x0 + 2 * BOUNDS_PAD, y1 - y0 + 2 * BOUNDS_PAD
    )


class SkeletonItem(QGraphicsItem):
    """One frame's skeleton. Lines are drawn in screen pixels, finer for a skier who is
    small on screen (see skeleton_scale); unsure joints are drawn dashed and faint."""

    def __init__(self) -> None:
        super().__init__()
        self.keypoints: np.ndarray | None = None
        self.scores: np.ndarray | None = None
        self.setZValue(8)  # under the drawings (10)

    def boundingRect(self) -> QRectF:
        return _bounds(self.keypoints)

    def set_pose(self, keypoints: np.ndarray | None, scores: np.ndarray | None) -> None:
        self.prepareGeometryChange()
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


SKI_PATH_COLOR = QColor("#ffd60a")
SKI_PATH_WIDTH = 3.0
SKI_PATH_STEP = 2.5  # screen pixels between the points drawn


class SkiPathItem(QGraphicsItem):
    """The ski path on one frame: a yellow line with a dark edge, in screen pixels (finer
    when the skier is small on screen). Opacity can vary along it (trail, future part)."""

    def __init__(self) -> None:
        super().__init__()
        self.points = np.zeros((0, 2))
        self.opacity_along = np.zeros(0)
        self.valid = np.zeros(0, bool)
        self.body_height = 0.0  # the skier's height in video pixels, for the line width
        self.setZValue(7)  # under the skeleton (8) and drawings (10)

    def boundingRect(self) -> QRectF:
        return _bounds(self.points)

    def set_path(self, points, opacity, valid, body_height: float) -> None:
        self.prepareGeometryChange()
        self.points, self.opacity_along, self.valid = points, opacity, valid
        self.body_height = body_height
        self.update()

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if len(self.points) < 2:
            return
        t = painter.worldTransform()
        on_screen = self.body_height * t.m11()
        scale = min(max(on_screen / FULL_SIZE_HEIGHT, MIN_SCALE), 1.0) if on_screen else 1.0
        x, y = self.points[:, 0], self.points[:, 1]
        w = t.m13() * x + t.m23() * y + t.m33()
        sx = (t.m11() * x + t.m21() * y + t.dx()) / w
        sy = (t.m12() * x + t.m22() * y + t.dy()) / w
        # Only on the picture: not over the black bars beside it (the path often runs
        # out of the frame). In overlay mode the parent is the other run's frame.
        parent = self.parentItem()
        area = parent.boundingRect() if parent else self.scene().sceneRect()
        device = painter.device()
        clip = QRectF(0, 0, device.width(), device.height())
        if not area.isEmpty():
            clip = clip.intersected(t.mapRect(area))
        # The whole run has ~2000 points, mostly off-screen while the camera pans: skip
        # segments entirely to one side of the picture, and join the rest into polylines
        # of one opacity each (drawing every point, or every segment on its own, would
        # slow playback down).
        m = (SKI_PATH_WIDTH + 2.5) * scale
        left, right, top, bottom = (
            clip.left() - m,
            clip.right() + m,
            clip.top() - m,
            clip.bottom() + m,
        )
        a, b = slice(None, -1), slice(1, None)
        outside = (
            ((sx[a] < left) & (sx[b] < left))
            | ((sx[a] > right) & (sx[b] > right))
            | ((sy[a] < top) & (sy[b] < top))
            | ((sy[a] > bottom) & (sy[b] > bottom))
        )
        keep = self.valid[a] & self.valid[b] & ~outside  # gaps: skis or camera unknown
        alpha = np.round(self.opacity_along[b] * 24) / 24
        joins = keep[:-1] & keep[1:] & (alpha[:-1] == alpha[1:])
        starts = np.flatnonzero(keep & ~np.concatenate([[False], joins]))
        ends = np.flatnonzero(keep & ~np.concatenate([joins, [False]]))
        # Points closer together on screen than SKI_PATH_STEP add nothing visible but cost
        # time (Qt strokes and joins every segment): keep one per step along the line.
        along = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(sx), np.diff(sy)))])
        bucket = np.floor(along / SKI_PATH_STEP)
        new_bucket = np.concatenate([[True], bucket[1:] != bucket[:-1]])
        xs, ys = sx.tolist(), sy.tolist()
        runs = []
        for s, e in zip(starts, ends, strict=True):
            chosen = s + np.flatnonzero(new_bucket[s : e + 2])
            chosen = [s, *(i for i in chosen.tolist() if s < i < e + 1), e + 1]
            runs.append((alpha[s], [QPointF(xs[i], ys[i]) for i in chosen]))
        painter.save()
        painter.resetTransform()
        painter.setClipRect(clip)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for color, width in ((OUTLINE, SKI_PATH_WIDTH + 2.5), (SKI_PATH_COLOR, SKI_PATH_WIDTH)):
            pen = QPen(color, width * scale, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            for opacity, line in runs:
                c = QColor(color)
                c.setAlphaF(color.alphaF() * float(opacity))
                pen.setColor(c)
                painter.setPen(pen)
                painter.drawPolyline(line)
        painter.restore()


class SkiPathOverlay:
    """Shows a clip's ski path frame by frame, as a trail or the whole run."""

    def __init__(self, scene: QGraphicsScene, parent: QGraphicsItem | None = None) -> None:
        self.item = SkiPathItem()
        if parent is not None:
            self.item.setParentItem(parent)
        else:
            scene.addItem(self.item)
        self.path = None
        self.body_height = 0.0
        self.mode = "trail"
        self.visible = False
        self.frame = 0

    def set_path(self, path, body_height: float | None = None) -> None:
        self.path = path
        self.body_height = body_height or 0.0
        self.set_frame(self.frame)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.set_frame(self.frame)

    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        self.set_frame(self.frame)

    def set_frame(self, index: int) -> None:
        self.frame = index
        if self.path is None or not self.visible:
            self.item.setVisible(False)
            return
        points, opacity, valid = self.path.visible(index, self.mode)
        self.item.set_path(points, opacity, valid, self.body_height)
        self.item.setVisible(True)
