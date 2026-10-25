"""Follow cam: keep a zoomed-in view centred on the tracked skier."""

from __future__ import annotations

from PySide6.QtCore import QPointF

from skianalys.core.pose.follow import follow_path, typical_height
from skianalys.core.pose.processing import Pose
from skianalys.ui.player_widget import MAX_ZOOM, PlayerView

SKIER_SHARE = 0.45  # when the follow cam starts, the skier fills this much of the view height
MIN_FOLLOW_ZOOM = 1.5


class FollowCam:
    """Centres ``view`` on the skier every frame while on. Starting it zooms in so the
    skier is a good size; the wheel still zooms while following."""

    def __init__(self, view: PlayerView) -> None:
        self.view = view
        self.path = None
        self.height: float | None = None
        self.on = False

    def set_pose(self, pose: Pose | None, fps: float) -> None:
        self.path = follow_path(pose, fps) if pose is not None else None
        self.height = typical_height(pose) if pose is not None else None
        if self.path is None:
            self.on = False

    @property
    def available(self) -> bool:
        return self.path is not None

    def start(self, frame: int) -> bool:
        if not self.available:
            return False
        self.on = True
        if self.view.zoom <= 1.0:  # zoom in to frame the skier (keep the user's zoom otherwise)
            self.view.zoom_to(self._framing_zoom())
        self.follow(frame)
        return True

    def stop(self) -> None:
        self.on = False

    def follow(self, frame: int) -> None:
        if self.on and self.path is not None and 0 <= frame < len(self.path):
            x, y = self.path[frame]
            self.view.centerOn(QPointF(float(x), float(y)))

    def _framing_zoom(self) -> float:
        """The zoom (relative to fit) at which the skier fills SKIER_SHARE of the view."""
        view = self.view
        fit_scale = view.transform().m11() / view.zoom
        if not self.height or fit_scale <= 0:
            return 3.0
        wanted_scale = SKIER_SHARE * view.viewport().height() / self.height
        return min(max(wanted_scale / fit_scale, MIN_FOLLOW_ZOOM), MAX_ZOOM)
