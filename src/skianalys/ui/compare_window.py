"""Two runs side by side (or over-under, or overlaid), synced at a shared moment."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.clipdata import ClipData, load_clip_data
from skianalys.core.markers import Marker
from skianalys.core.pose.follow import typical_height
from skianalys.core.pose.processing import Pose, process
from skianalys.core.pose.ski_path import ski_path
from skianalys.core.pose.track import load_track
from skianalys.core.timing import sync_points
from skianalys.core.video.motion import MIN_QUALITY
from skianalys.ui.follow_cam import FollowCam
from skianalys.ui.icons import icon_button, set_icon
from skianalys.ui.playback import SPEEDS, Playback
from skianalys.ui.player_widget import FrameItem, PlayerView
from skianalys.ui.pose_view import PoseOverlay, SkiPathOverlay
from skianalys.ui.sync import SyncedPair
from skianalys.ui.timeline import Timeline, format_time

log = logging.getLogger(__name__)

LAYOUTS = ("Side by side", "Over-under", "Overlay")
CTRL = Qt.KeyboardModifier.ControlModifier
CACHE_BYTES = 256 * 2**20  # per clip: two clips are open at once
ALIGN_WHEEL_STEP = 1.02  # overlay scale per wheel notch


def _load_pose(path: Path, fps: float) -> tuple[Pose | None, object]:
    """The run's processed pose and ski path (None where it isn't tracked, or tracked
    before camera motion was measured)."""
    try:
        track = load_track(path)
    except Exception:
        log.exception("Could not read tracking for %s", path)
        return None, None
    if track is None:
        return None, None
    pose = process(track, fps or 25)
    path_on_snow = None
    if track.camera is not None:
        path_on_snow = ski_path(pose, track.camera, track.camera_quality >= MIN_QUALITY, fps or 25)
    return pose, path_on_snow


def _load(path: Path) -> ClipData:
    try:
        return load_clip_data(path)
    except Exception:  # a broken sidecar shouldn't stop comparing the videos
        log.exception("Could not read data for %s", path)
        return ClipData()


class OverlayAligner:
    """Input handler for the overlay view: Alt+drag moves the overlaid run, Alt+wheel
    scales it around the pointer. Everything else falls through to pan and zoom."""

    tool = "select"

    def __init__(self, item: FrameItem) -> None:
        self.item = item
        self.enabled = False
        self._from: QPointF | None = None

    def _active(self, modifiers) -> bool:
        return self.enabled and bool(modifiers & Qt.KeyboardModifier.AltModifier)

    def press(self, pos, button, modifiers, global_pos) -> bool:
        if button == Qt.MouseButton.LeftButton and self._active(modifiers):
            self._from = pos
            return True
        return False

    def move(self, pos, buttons, modifiers) -> bool:
        if self._from is None:
            return False
        self.item.moveBy(pos.x() - self._from.x(), pos.y() - self._from.y())
        self._from = pos
        return True

    def release(self, pos, button, modifiers) -> bool:
        if self._from is None:
            return False
        self._from = None
        return True

    def double_click(self, pos, button, modifiers, global_pos) -> bool:
        return False

    def wheel(self, pos, delta, modifiers) -> bool:
        if not self._active(modifiers):
            return False
        local = self.item.mapFromScene(pos)  # keep the point under the mouse fixed
        scale = self.item.scale() * ALIGN_WHEEL_STEP ** (delta / 120)
        self.item.setScale(scale)
        self.item.setPos(pos - local * scale)
        return True


class ClipPane(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.header = QLabel()
        self.header.setTextFormat(Qt.TextFormat.RichText)
        self.view = PlayerView()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(self.header)
        layout.addWidget(self.view, 1)


class CompareWindow(QMainWindow):
    """Clip A and clip B on one clock (see SyncedPair)."""

    def __init__(self, path_a: str | Path, path_b: str | Path, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.paths = (Path(path_a), Path(path_b))
        self.data = tuple(_load(p) for p in self.paths)
        self.names = tuple(
            d.run.display_name(p.stem) for d, p in zip(self.data, self.paths, strict=True)
        )
        self.setWindowTitle(f"Compare - {self.names[0]} vs {self.names[1]}")
        self.resize(1500, 860)

        self.playbacks = tuple(Playback(p, self, cache_bytes=CACHE_BYTES) for p in self.paths)
        self.pair = SyncedPair(*self.playbacks, parent=self)
        self.panes = (ClipPane(), ClipPane())
        # Overlay mode: B's frames (and skeleton) on top of A's view.
        view_a = self.panes[0].view
        self.overlay = FrameItem()
        self.overlay.setZValue(5)
        self.overlay.setVisible(False)
        view_a.scene().addItem(self.overlay)
        self.skeletons = tuple(PoseOverlay(pane.view.scene()) for pane in self.panes)
        self.overlay_skeleton = PoseOverlay(view_a.scene(), parent=self.overlay)
        self.follow_cams = tuple(FollowCam(pane.view) for pane in self.panes)
        self.ski_paths = tuple(SkiPathOverlay(pane.view.scene()) for pane in self.panes)
        self.overlay_ski_path = SkiPathOverlay(view_a.scene(), parent=self.overlay)
        for i, playback in enumerate(self.playbacks):
            pose, path_on_snow = _load_pose(self.paths[i], playback.info.average_fps)
            height = typical_height(pose) if pose is not None else None
            self.ski_paths[i].set_path(path_on_snow, height)
            if i == 1:
                self.overlay_ski_path.set_path(path_on_snow, height)
            self.skeletons[i].set_pose(pose)
            self.follow_cams[i].set_pose(pose, playback.info.average_fps)
            self.panes[i].view.panned.connect(lambda: self.follow.setChecked(False))
            if i == 1:
                self.overlay_skeleton.set_pose(pose)
        self.aligner = OverlayAligner(self.overlay)
        view_a.input_handler = self.aligner
        self._last_b: tuple[int, object] | None = None
        self._overlay_placed = False

        self.splitter = QSplitter()
        for pane in self.panes:
            self.splitter.addWidget(pane)
        self._build_toolbar()
        self._build_transport()
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(self.splitter, 1)
        layout.addLayout(self.transport)
        self.setCentralWidget(central)
        self._build_menu()

        self.playbacks[0].frame_shown.connect(self._on_frame_a)
        self.playbacks[1].frame_shown.connect(self._on_frame_b)
        self.pair.position_changed.connect(self._on_position)
        self.pair.state_changed.connect(self._update_controls)
        self.pair.range_changed.connect(self._on_range)
        self._on_range()
        self._apply_layout()
        self._on_sync_choice()  # sync at the first shared gate, if any

    # --- building ------------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        bar = QToolBar("Compare", self)
        bar.setMovable(False)
        self.addToolBar(bar)
        self.layout_box = QComboBox()
        self.layout_box.addItems(LAYOUTS)
        self.layout_box.currentIndexChanged.connect(self._apply_layout)
        bar.addWidget(QLabel(" View "))
        bar.addWidget(self.layout_box)
        bar.addSeparator()

        self.sync_box = QComboBox()
        self.sync_box.setToolTip("The moment both runs are lined up at")
        for name, time_a, time_b in sync_points(self.data[0].markers, self.data[1].markers):
            self.sync_box.addItem(name, (time_a, time_b))
        self.sync_box.currentIndexChanged.connect(self._on_sync_choice)
        bar.addWidget(QLabel(" Sync at "))
        bar.addWidget(self.sync_box)
        earlier = QPushButton("◀")
        later = QPushButton("▶")
        earlier.setToolTip("Show B one frame earlier (, key; Ctrl+, for 10)")
        later.setToolTip("Show B one frame later (. key; Ctrl+. for 10)")
        earlier.clicked.connect(lambda: self.pair.nudge_b(-1))
        later.clicked.connect(lambda: self.pair.nudge_b(1))
        self.nudge_label = QLabel()
        for widget in (earlier, later):
            widget.setFixedWidth(28)
        bar.addWidget(QLabel("  B "))
        bar.addWidget(earlier)
        bar.addWidget(self.nudge_label)
        bar.addWidget(later)
        bar.addSeparator()

        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(10, 90)
        self.opacity.setValue(50)
        self.opacity.setFixedWidth(120)
        self.opacity.valueChanged.connect(lambda v: self.overlay.setOpacity(v / 100))
        self.overlay.setOpacity(self.opacity.value() / 100)  # not only once it moves
        self.opacity_label = QLabel(" B opacity ")
        self.reset_align = QPushButton("Reset alignment")
        self.reset_align.setToolTip("Overlay: Alt+drag moves B, Alt+wheel scales it")
        self.reset_align.clicked.connect(self._place_overlay)
        self.overlay_widgets = [
            bar.addWidget(self.opacity_label),
            bar.addWidget(self.opacity),
            bar.addWidget(self.reset_align),
        ]
        self.show_skeletons = QCheckBox("Skeletons")
        self.show_skeletons.setChecked(True)
        self.show_skeletons.toggled.connect(self._toggle_skeletons)
        self.follow = QCheckBox("Follow skiers")
        self.follow.setToolTip("Zoom in and keep each tracked skier centred (C)")
        self.follow.setEnabled(any(cam.available for cam in self.follow_cams))
        self.follow.toggled.connect(self._toggle_follow)
        bar.addSeparator()
        bar.addWidget(self.show_skeletons)
        bar.addWidget(self.follow)
        self.show_ski_paths = QCheckBox("Ski paths")
        self.show_ski_paths.setToolTip(
            "The line each run's skis draw on the snow (runs tracked with camera motion)"
        )
        self.show_ski_paths.setEnabled(any(p.path is not None for p in self.ski_paths))
        self.show_ski_paths.toggled.connect(self._toggle_ski_paths)
        self.show_ski_paths.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        bar.addWidget(self.show_ski_paths)
        for widget in bar.findChildren(QWidget):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _build_transport(self) -> None:
        pair = self.pair
        self.play_button = icon_button("play", "Play", "Play / pause both (Space)", pair.toggle)
        buttons = [
            icon_button(
                "prev_frame", "Previous frame", "Both runs one frame back (Left)",
                lambda: pair.step(-1),
            ),
            self.play_button,
            icon_button(
                "next_frame", "Next frame", "Both runs one frame on (Right)", lambda: pair.step(1)
            ),
        ]  # fmt: skip
        self.speed_box = QComboBox()
        for speed in SPEEDS:
            self.speed_box.addItem(f"{speed:g}×", speed)
        self.speed_box.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_box.currentIndexChanged.connect(
            lambda: self.pair.set_speed(self.speed_box.currentData())
        )
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._on_scrub)
        self.position_label = QLabel()
        self.position_label.setMinimumWidth(190)
        for widget in (self.play_button, self.speed_box):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        controls = QHBoxLayout()
        controls.setSpacing(2)
        for button in buttons:
            controls.addWidget(button)
        controls.addSpacing(14)
        controls.addWidget(self.position_label)
        controls.addStretch()
        controls.addWidget(self.speed_box)
        self.transport = QVBoxLayout()
        self.transport.setContentsMargins(8, 0, 8, 4)
        self.transport.setSpacing(0)
        self.transport.addWidget(self.timeline)
        self.transport.addLayout(controls)

    def _build_menu(self) -> None:
        pair = self.pair
        menu = self.menuBar().addMenu("&Playback")
        for text, key, slot in [
            ("Play / pause", "Space", pair.toggle),
            ("Play forward (again: faster)", "L", pair.forward),
            ("Pause", "K", pair.pause),
            ("Play backwards (again: faster)", "J", pair.reverse),
            ("Faster", "Up", pair.faster),
            ("Slower", "Down", pair.slower),
            ("Next frame", "Right", lambda: pair.step(1)),
            ("Previous frame", "Left", lambda: pair.step(-1)),
            ("Forward 10 frames", "Shift+Right", lambda: pair.step(10)),
            ("Back 10 frames", "Shift+Left", lambda: pair.step(-10)),
            ("Go to sync point", "Home", lambda: pair.seek_time(0.0)),
            # Key codes, not strings: in a key-sequence string "," separates chords.
            ("B one frame earlier", Qt.Key.Key_Comma, lambda: pair.nudge_b(-1)),
            ("B one frame later", Qt.Key.Key_Period, lambda: pair.nudge_b(1)),
            ("B ten frames earlier", CTRL | Qt.Key.Key_Comma, lambda: pair.nudge_b(-10)),
            ("B ten frames later", CTRL | Qt.Key.Key_Period, lambda: pair.nudge_b(10)),
            ("Fit both to window", "Ctrl+0", self._fit),
            ("Follow skiers", "C", lambda: self.follow.setChecked(not self.follow.isChecked())),
            ("Close", "Ctrl+W", self.close),
        ]:
            action = QAction(text, self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda _=False, s=slot: s())
            menu.addAction(action)

    # --- sync and layout -----------------------------------------------------------------

    def _on_sync_choice(self) -> None:
        time_a, time_b = self.sync_box.currentData()
        self.pair.set_anchors(time_a, time_b)

    def _on_range(self) -> None:
        self.timeline.set_clip(self.pair.info)
        # A's markers, placed on the synced timeline, to navigate by gates.
        shifted = []
        for marker in self.data[0].markers:
            index = self.pair.index_of(marker.time - self.pair.offset(0))
            shifted.append(Marker.from_dict({**marker.to_dict(), "frame": index}))
        self.timeline.set_markers(shifted)
        self.timeline.set_position(self.pair.index)
        frames = self.pair.nudge
        fps_b = self.playbacks[1].info.average_fps or 25
        self.nudge_label.setText(f" {frames:+d} fr ({frames / fps_b:+.2f} s) ")
        self._update_labels()

    def _apply_layout(self) -> None:
        mode = LAYOUTS[self.layout_box.currentIndex()]
        overlay = mode == "Overlay"
        self.splitter.setOrientation(
            Qt.Orientation.Vertical if mode == "Over-under" else Qt.Orientation.Horizontal
        )
        self.panes[1].setVisible(not overlay)
        self.overlay.setVisible(overlay)
        self.aligner.enabled = overlay
        for action in self.overlay_widgets:
            action.setVisible(overlay)
        if overlay and self._last_b is not None:
            self._show_b(*self._last_b)
        self._update_labels()

    def _place_overlay(self) -> None:
        """Scale B to cover A's frame, at the same position."""
        info_a, info_b = (p.info for p in self.playbacks)
        self.overlay.setScale(info_a.width / info_b.width if info_b.width else 1.0)
        self.overlay.setPos(0, 0)

    def _toggle_follow(self, on: bool) -> None:
        for cam, playback in zip(self.follow_cams, self.playbacks, strict=True):
            if on:
                cam.start(max(playback.shown_index, 0))
            else:
                cam.stop()

    def _toggle_ski_paths(self, visible: bool) -> None:
        for overlay in (*self.ski_paths, self.overlay_ski_path):
            overlay.set_visible(visible)

    def _toggle_skeletons(self, visible: bool) -> None:
        for overlay in (*self.skeletons, self.overlay_skeleton):
            overlay.set_visible(visible)

    def _fit(self) -> None:
        self.follow.setChecked(False)
        for pane in self.panes:
            pane.view.fit()

    # --- frames and position -------------------------------------------------------------

    def _on_frame_a(self, index: int, image) -> None:
        self.panes[0].view.show_image(image)
        self.skeletons[0].set_frame(index)
        self.follow_cams[0].follow(index)
        self.ski_paths[0].set_frame(index)

    def _on_frame_b(self, index: int, image) -> None:
        self._last_b = (index, image)
        self._show_b(index, image)

    def _show_b(self, index: int, image) -> None:
        if self.overlay.isVisible():
            if not self._overlay_placed:
                self._place_overlay()
                self._overlay_placed = True
            self.overlay.set_image(image)
            self.overlay_skeleton.set_frame(index)
            self.overlay_ski_path.set_frame(index)
        else:
            self.panes[1].view.show_image(image)
            self.skeletons[1].set_frame(index)
            self.follow_cams[1].follow(index)
            self.ski_paths[1].set_frame(index)

    def _on_scrub(self, index: int) -> None:
        self.pair.pause()
        self.pair.seek(index)

    def _on_position(self, index: int) -> None:
        self.timeline.set_position(index)
        self._update_labels()

    def _update_labels(self) -> None:
        pair = self.pair
        sync_name = self.sync_box.currentText() or "sync point"
        self.position_label.setText(f"{pair.t:+.2f} s from {sync_name}")
        overlay = self.overlay.isVisible()
        for i, pane in enumerate(self.panes):
            clip_time = pair.clip_time(i)
            state = "" if pair.in_clip(i) else "  <i>(outside this clip)</i>"
            role = "A" if i == 0 else "B"
            text = f"<b>{role} · {self.names[i]}</b>   {format_time(max(clip_time, 0), 2)}{state}"
            if overlay and i == 0:
                text += f"   <span>with <b>B · {self.names[1]}</b> overlaid</span>"
            pane.header.setText(text)

    def _update_controls(self) -> None:
        pair = self.pair
        self.play_button.setText(
            "Play" if not pair.playing else ("Pause" if pair.direction > 0 else "Pause ◀")
        )
        playing = "pause" if pair.playing else "play"
        if self.play_button.property("skianalys_icon") != playing:
            set_icon(self.play_button, playing)
        self.speed_box.blockSignals(True)
        self.speed_box.setCurrentIndex(SPEEDS.index(pair.speed))
        self.speed_box.blockSignals(False)

    def closeEvent(self, event) -> None:
        self.pair.close()
        super().closeEvent(event)
