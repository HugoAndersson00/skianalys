"""Two videos side by side (or over-under, or overlaid), as a page of the main window:
each plays on its own, and once synced at a shared moment the shared controls play both
on one clock."""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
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
from skianalys.ui.theme import muted
from skianalys.ui.timeline import Timeline, format_time
from skianalys.ui.video_files import VIDEO_FILTER, dropped_videos

log = logging.getLogger(__name__)

LAYOUTS = ("Side by side", "Over-under", "Overlay")
ROLES = ("A", "B")
OWN_SYNC = "Synced frames"  # the sync point set with the Sync button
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


def _speed_box() -> QComboBox:
    box = QComboBox()
    for speed in SPEEDS:
        box.addItem(f"{speed:g}×", speed)
    box.setCurrentIndex(SPEEDS.index(1.0))
    box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return box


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
    """One video slot: the picture with its own timeline and controls. Empty until a
    video is opened or dropped on it."""

    open_requested = Signal()
    videos_dropped = Signal(list)  # [Path], the first for this slot
    play_requested = Signal()
    step_requested = Signal(int)  # frames
    seek_requested = Signal(int)  # frame index, -1 for the last

    def __init__(self, role: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.header = QLabel()
        self.header.setTextFormat(Qt.TextFormat.RichText)
        self.open_button = QPushButton("Open video...")
        self.open_button.setToolTip(f"Choose the video for {role} (or drop one here)")
        self.open_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.open_button.clicked.connect(lambda: self.open_requested.emit())
        self.top = top = QHBoxLayout()
        top.setContentsMargins(4, 0, 0, 0)
        top.addWidget(self.header, 1)
        top.addWidget(self.open_button)

        self.view = PlayerView()
        self.placeholder = QLabel(
            f"<p style='font-size:15pt'><b>Video {role}</b></p>"
            "<p>Drop a video here<br>or press <b>Open video...</b></p>"
        )
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack = QStackedWidget()  # sized to the video's shape by CompareView
        self.stack.addWidget(self.placeholder)
        self.stack.addWidget(self.view)

        self.timeline = Timeline()
        self.play_button = icon_button(
            "play",
            "Play",
            f"Play / pause {role} on its own",
            lambda: self.play_requested.emit(),
        )
        self.buttons = [
            icon_button(
                "first", "First frame", f"{role} to its first frame",
                lambda: self.seek_requested.emit(0),
            ),
            icon_button(
                "prev_frame", "Previous frame", f"{role} one frame back",
                lambda: self.step_requested.emit(-1),
            ),
            self.play_button,
            icon_button(
                "next_frame", "Next frame", f"{role} one frame on",
                lambda: self.step_requested.emit(1),
            ),
            icon_button(
                "last", "Last frame", f"{role} to its last frame",
                lambda: self.seek_requested.emit(-1),
            ),
        ]  # fmt: skip
        self.speed_box = _speed_box()
        self.speed_box.setToolTip(f"Speed of {role} when it plays on its own")
        self.controls = controls = QHBoxLayout()  # one row, to leave the height to the video
        controls.setSpacing(2)
        for button in self.buttons:
            controls.addWidget(button)
        controls.addWidget(self.timeline, 1)
        controls.addWidget(self.speed_box)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addLayout(top)
        layout.addWidget(self.stack)
        layout.addLayout(controls)
        self._apply_colours()
        self.set_loaded(False)

    def chrome_height(self) -> int:
        """The pane's height besides the video."""
        margins = self.layout().contentsMargins()
        return (
            self.top.sizeHint().height()
            + self.controls.sizeHint().height()
            + 2 * self.layout().spacing()
            + margins.top()
            + margins.bottom()
        )

    def _apply_colours(self) -> None:
        # Where the picture doesn't reach (a short, wide window; zoomed out to the edge),
        # the page's own colour rather than black bars.
        self.view.setBackgroundBrush(self.palette().color(QPalette.ColorRole.Window))
        self.placeholder.setStyleSheet(
            f"QLabel {{ border: 2px dashed {muted().name()}; border-radius: 8px; }}"
        )

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:  # dark / light theme
            self._apply_colours()

    def set_loaded(self, loaded: bool) -> None:
        self.stack.setCurrentWidget(self.view if loaded else self.placeholder)
        for widget in (self.timeline, *self.buttons, self.speed_box):
            widget.setEnabled(loaded)

    def set_playing(self, playing: bool) -> None:
        name = "pause" if playing else "play"
        if self.play_button.property("skianalys_icon") != name:
            set_icon(self.play_button, name)
        self.play_button.setText("Pause" if playing else "Play")

    def dragEnterEvent(self, event) -> None:
        if dropped_videos(event.mimeData()):
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        if dropped_videos(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = dropped_videos(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.videos_dropped.emit(paths)


class CompareView(QWidget):
    """Video A and video B. Each plays on its own with the controls under it; Sync lines
    them up at the frames they show (or at a gate both runs have), and the shared
    controls at the bottom then play both on one clock (see SyncedPair).

    Its keys are in ``menu``, for the window to show while this page is up."""

    close_requested = Signal()

    def __init__(
        self,
        path_a: str | Path | None = None,
        path_b: str | Path | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.paths: list[Path | None] = [None, None]
        self.data = [ClipData(), ClipData()]
        self.names = ["", ""]
        self.playbacks: list[Playback | None] = [None, None]
        self.pair: SyncedPair | None = None  # once both videos are open
        self._moved: int | None = None  # the video last moved on its own, since syncing
        self.panes = (ClipPane("A"), ClipPane("B"))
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
        for i, pane in enumerate(self.panes):
            pane.view.panned.connect(lambda: self.follow.setChecked(False))
            pane.open_requested.connect(partial(self.choose, i))
            pane.videos_dropped.connect(partial(self.load_dropped, slot=i))
            pane.play_requested.connect(partial(self._solo_toggle, i))
            pane.step_requested.connect(partial(self._solo_step, i))
            pane.seek_requested.connect(partial(self._solo_seek, i))
            pane.timeline.scrubbed.connect(partial(self._solo_seek, i))
            pane.speed_box.currentIndexChanged.connect(partial(self._solo_speed, i))
        self.aligner = OverlayAligner(self.overlay)
        view_a.input_handler = self.aligner
        self._last_b: tuple[int, object] | None = None
        self._overlay_placed = False

        self.splitter = QSplitter()
        for pane in self.panes:
            self.splitter.addWidget(pane)
        self.splitter.splitterMoved.connect(lambda *_: self._fit_videos())
        self._build_toolbar()
        self._build_transport()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.splitter)
        layout.addWidget(self.shared_bar)
        layout.addStretch(1)  # spare height goes under the controls, not around the videos
        self._build_menu()

        for i, path in enumerate((path_a, path_b)):
            if path is not None:
                self._open(i, Path(path))  # raises if it can't be read
        self._apply_layout()
        self._update_all()

    # --- building ------------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        self.toolbar = bar = QToolBar("Side by side", self)
        bar.setMovable(False)
        self.layout_box = QComboBox()
        self.layout_box.addItems(LAYOUTS)
        self.layout_box.currentIndexChanged.connect(self._apply_layout)
        bar.addWidget(QLabel(" View "))
        bar.addWidget(self.layout_box)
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
        self.follow.toggled.connect(self._toggle_follow)
        bar.addSeparator()
        bar.addWidget(self.show_skeletons)
        bar.addWidget(self.follow)
        self.show_ski_paths = QCheckBox("Ski paths")
        self.show_ski_paths.setToolTip(
            "The line each run's skis draw on the snow (runs tracked with camera motion)"
        )
        self.show_ski_paths.toggled.connect(self._toggle_ski_paths)
        bar.addWidget(self.show_ski_paths)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        self.close_button = QPushButton("Close side by side")
        self.close_button.setToolTip("Back to the single video (Ctrl+W)")
        self.close_button.clicked.connect(lambda: self.close_requested.emit())
        bar.addWidget(self.close_button)
        for widget in bar.findChildren(QWidget):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _build_transport(self) -> None:
        """The shared controls: sync the two videos, then play and step them together."""
        self.play_button = icon_button(
            "play", "Play", "Play / pause both (Space)", self._both_toggle
        )
        self.together_buttons = [
            icon_button(
                "prev_frame", "Previous frame", "Both videos one frame back (Left)",
                lambda: self._both("step", -1),
            ),
            self.play_button,
            icon_button(
                "next_frame", "Next frame", "Both videos one frame on (Right)",
                lambda: self._both("step", 1),
            ),
        ]  # fmt: skip
        self.sync_button = QPushButton("Sync")
        self.sync_button.setToolTip(
            "Line the videos up at the frames they show now (e.g. both skiers at the same "
            "gate): the shared controls then play them together (S)"
        )
        self.sync_button.clicked.connect(self.sync_here)
        self.sync_box = QComboBox()
        self.sync_box.setToolTip("The moment both videos are lined up at")
        self.sync_box.setMinimumWidth(130)
        self.sync_box.currentIndexChanged.connect(self._on_sync_choice)
        earlier = QPushButton("◀")
        later = QPushButton("▶")
        earlier.setToolTip("Show B one frame earlier (, key; Ctrl+, for 10)")
        later.setToolTip("Show B one frame later (. key; Ctrl+. for 10)")
        earlier.clicked.connect(lambda: self._nudge(-1))
        later.clicked.connect(lambda: self._nudge(1))
        for widget in (earlier, later):
            widget.setFixedWidth(28)
        self.nudge_label = QLabel()
        self.speed_box = _speed_box()
        self.speed_box.setToolTip("Speed of both videos together (Up / Down)")
        self.speed_box.currentIndexChanged.connect(self._on_speed_box)
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._on_scrub)
        self.position_label = QLabel()
        self.position_label.setMinimumWidth(190)
        for widget in (self.sync_button, self.sync_box, earlier, later):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sync_widgets = [self.sync_box, earlier, later, self.nudge_label, self.timeline]

        controls = QHBoxLayout()
        controls.setSpacing(2)
        title = QLabel("<b>Both videos</b>")
        controls.addWidget(title)
        controls.addSpacing(8)
        for button in self.together_buttons:
            controls.addWidget(button)
        controls.addSpacing(10)
        controls.addWidget(self.sync_button)
        controls.addWidget(QLabel(" at "))
        controls.addWidget(self.sync_box)
        controls.addWidget(QLabel("  B "))
        controls.addWidget(earlier)
        controls.addWidget(self.nudge_label)
        controls.addWidget(later)
        controls.addSpacing(14)
        controls.addWidget(self.position_label)
        controls.addStretch()
        controls.addWidget(self.speed_box)
        self.shared_bar = QFrame()
        self.shared_bar.setFrameShape(QFrame.Shape.StyledPanel)
        transport = QVBoxLayout(self.shared_bar)
        transport.setContentsMargins(8, 2, 8, 4)
        transport.setSpacing(0)
        transport.addWidget(self.timeline)
        transport.addLayout(controls)

    def _build_menu(self) -> None:
        """The page's keys. They are actions of the page too, so they work while it shows
        (and only then), with or without the menu in a menu bar."""
        self.menu = menu = QMenu("&Side by side", self)
        for text, key, slot in [
            ("Open video A...", None, lambda: self.choose(0)),
            ("Open video B...", None, lambda: self.choose(1)),
            (None, None, None),
            ("Play / pause both", "Space", self._both_toggle),
            ("Play forward (again: faster)", "L", lambda: self._both("forward")),
            ("Pause", "K", lambda: self._both("pause")),
            ("Play backwards (again: faster)", "J", lambda: self._both("reverse")),
            ("Faster", "Up", lambda: self._both("faster")),
            ("Slower", "Down", lambda: self._both("slower")),
            ("Next frame", "Right", lambda: self._both("step", 1)),
            ("Previous frame", "Left", lambda: self._both("step", -1)),
            ("Forward 10 frames", "Shift+Right", lambda: self._both("step", 10)),
            ("Back 10 frames", "Shift+Left", lambda: self._both("step", -10)),
            ("Sync at the frames shown", "S", self.sync_here),
            ("Go to sync point", "Home", self._go_to_sync),
            # Key codes, not strings: in a key-sequence string "," separates chords.
            ("B one frame earlier", Qt.Key.Key_Comma, lambda: self._nudge(-1)),
            ("B one frame later", Qt.Key.Key_Period, lambda: self._nudge(1)),
            ("B ten frames earlier", CTRL | Qt.Key.Key_Comma, lambda: self._nudge(-10)),
            ("B ten frames later", CTRL | Qt.Key.Key_Period, lambda: self._nudge(10)),
            ("Fit both to window", "Ctrl+0", self._fit),
            ("Follow skiers", "C", lambda: self.follow.setChecked(not self.follow.isChecked())),
            (None, None, None),
            ("Close side by side", "Ctrl+W", lambda: self.close_requested.emit()),
        ]:
            if text is None:
                menu.addSeparator()
                continue
            action = QAction(text, self)
            if key is not None:
                action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda _=False, s=slot: s())
            menu.addAction(action)
            self.addAction(action)

    # --- opening videos ------------------------------------------------------------------

    def choose(self, i: int) -> None:
        """Pick the video for slot i with a file dialog."""
        known = [p for p in (self.paths[i], self.paths[1 - i]) if p is not None]
        start = str(known[0].parent) if known else ""
        path, _ = QFileDialog.getOpenFileName(self, f"Open video {ROLES[i]}", start, VIDEO_FILTER)
        if path:
            self.load(i, path)

    def load(self, i: int, path: str | Path) -> bool:
        """Show the video in slot i (replacing what was there)."""
        try:
            self._open(i, Path(path))
        except Exception as exc:  # show any probe/decode failure to the user
            QMessageBox.critical(self, "Could not open video", f"{path}\n\n{exc}")
            return False
        self._update_all()
        return True

    def load_dropped(self, paths: list[Path], slot: int | None = None) -> None:
        """Dropped videos: the first into ``slot`` (or the first empty one), a second
        into the other slot."""
        if slot is None:
            slot = next((i for i, p in enumerate(self.playbacks) if p is None), 0)
        for n, path in enumerate(paths[:2]):
            self.load((slot + n) % 2, path)

    def _open(self, i: int, path: Path) -> None:
        playback = Playback(path, self, cache_bytes=CACHE_BYTES)
        self._end_pair()
        old = self.playbacks[i]
        if old is not None:
            old.close()
            old.deleteLater()
        self.paths[i], self.data[i], self.playbacks[i] = path, _load(path), playback
        self.names[i] = self.data[i].run.display_name(path.stem)
        # partial, not a lambda: frames still on their way from a replaced video carry
        # their playback, and are dropped.
        playback.frame_shown.connect(partial(self._on_frame, i, playback))
        playback.position_changed.connect(partial(self._on_clip_position, i, playback))
        playback.state_changed.connect(partial(self._update_clip_controls, i))
        pane = self.panes[i]
        pane.set_loaded(True)
        pane.timeline.set_clip(playback.info)
        pane.timeline.set_markers(self.data[i].markers)
        playback.set_speed(pane.speed_box.currentData())

        fps = playback.info.average_fps
        pose, path_on_snow = _load_pose(path, fps)
        height = typical_height(pose) if pose is not None else None
        self.ski_paths[i].set_path(path_on_snow, height)
        self.skeletons[i].set_pose(pose)
        self.follow_cams[i].set_pose(pose, fps)
        if i == 1:
            self.overlay_ski_path.set_path(path_on_snow, height)
            self.overlay_skeleton.set_pose(pose)
            self._last_b = None
        self._overlay_placed = False  # re-fit B over A for the new size
        if self.follow.isChecked():
            self.follow_cams[i].start(0)
        self._start_pair()

    def _start_pair(self) -> None:
        if None in self.playbacks:
            return
        self.pair = SyncedPair(*self.playbacks, parent=self)
        self.pair.set_speed(self.speed_box.currentData())
        self.pair.position_changed.connect(self._on_position)
        self.pair.state_changed.connect(self._update_controls)
        self.pair.range_changed.connect(self._on_range)
        self._moved = None
        self.sync_box.blockSignals(True)
        self.sync_box.clear()
        for name, time_a, time_b in sync_points(self.data[0].markers, self.data[1].markers):
            self.sync_box.addItem(name, (time_a, time_b))
        self.sync_box.blockSignals(False)
        self._on_sync_choice()  # at the first shared gate, if any

    def _end_pair(self) -> None:
        if self.pair is not None:
            self.pair.close()
            self.pair.deleteLater()
            self.pair = None
        self.sync_box.blockSignals(True)
        self.sync_box.clear()
        self.sync_box.blockSignals(False)
        self.timeline.set_clip(None)

    def dragEnterEvent(self, event) -> None:
        if dropped_videos(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # dropped outside both slots
        paths = dropped_videos(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.load_dropped(paths)

    # --- one video on its own ------------------------------------------------------------

    def _solo(self, i: int) -> Playback | None:
        """Video i, to move on its own: the shared playback stops. The shared controls
        later carry on from where it is."""
        playback = self.playbacks[i]
        if playback is not None and self.pair is not None:
            self.pair.pause()
            self._moved = i
        return playback

    def _solo_toggle(self, i: int) -> None:
        if playback := self._solo(i):
            playback.toggle()

    def _solo_step(self, i: int, frames: int) -> None:
        if playback := self._solo(i):
            playback.step(frames)

    def _solo_seek(self, i: int, index: int) -> None:
        if playback := self._solo(i):
            playback.pause()
            playback.seek(playback.last if index < 0 else index)

    def _solo_speed(self, i: int, _index: int = 0) -> None:
        if playback := self.playbacks[i]:
            playback.set_speed(self.panes[i].speed_box.currentData())

    # --- both together -------------------------------------------------------------------

    def _together(self) -> SyncedPair | None:
        """The pair, ready for a shared control: solo playback stops, and a video moved
        on its own stays where it is while the other one lines up with it."""
        pair = self.pair
        if pair is None:
            return None
        for playback in self.playbacks:
            playback.pause()
        if self._moved is not None:
            pair.hold(self._moved)
            self._moved = None
            self._update_labels()
        return pair

    def _both(self, method: str, *args) -> None:
        """A shared control: both videos in sync, or the only one open."""
        if pair := self._together():
            getattr(pair, method)(*args)
            return
        for playback in self.playbacks:
            if playback is not None:
                getattr(playback, method)(*args)

    def _both_toggle(self) -> None:
        self._both("toggle")

    def _go_to_sync(self) -> None:
        if pair := self._together():
            pair.seek_time(0.0)

    def _nudge(self, frames: int) -> None:
        if pair := self._together():
            pair.nudge_b(frames)

    def _on_scrub(self, index: int) -> None:
        if pair := self._together():
            pair.pause()
            pair.seek(index)

    def _on_speed_box(self) -> None:
        if self.pair is not None:
            self.pair.set_speed(self.speed_box.currentData())

    def sync_here(self) -> None:
        """Sync at the frames the two videos show now."""
        if self.pair is None:
            return
        self.pair.pause()
        for playback in self.playbacks:
            playback.pause()
        times = tuple(p.info.time_of(p.index) for p in self.playbacks)
        index = self.sync_box.findText(OWN_SYNC)
        self.sync_box.blockSignals(True)
        if index < 0:
            self.sync_box.insertItem(0, OWN_SYNC, times)
            index = 0
        else:
            self.sync_box.setItemData(index, times)
        self.sync_box.setCurrentIndex(index)
        self.sync_box.blockSignals(False)
        self._on_sync_choice()

    # --- sync and layout -----------------------------------------------------------------

    def _on_sync_choice(self) -> None:
        if self.pair is None or self.sync_box.currentIndex() < 0:
            return
        for playback in self.playbacks:
            playback.pause()
        self._moved = None
        time_a, time_b = self.sync_box.currentData()
        self.pair.set_anchors(time_a, time_b)

    def _on_range(self) -> None:
        pair = self.pair
        if pair is None:
            return
        self.timeline.set_clip(pair.info)
        # A's markers, placed on the synced timeline, to navigate by gates.
        shifted = []
        for marker in self.data[0].markers:
            index = pair.index_of(marker.time - pair.offset(0))
            shifted.append(Marker.from_dict({**marker.to_dict(), "frame": index}))
        self.timeline.set_markers(shifted)
        self.timeline.set_position(pair.index)
        frames = pair.nudge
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
        self._fit_videos()
        self._update_labels()

    def _fit_videos(self) -> None:
        """Give the video areas the videos' own shape, as large as the page allows: the
        picture fills its area (no bars around it) and its controls sit right under it.
        The taller of the two shapes decides, so the videos line up."""
        overlay = LAYOUTS[self.layout_box.currentIndex()] == "Overlay"
        clips = self.playbacks[:1] if overlay else self.playbacks
        aspect = max(
            (p.info.height / p.info.width for p in clips if p is not None and p.info.width),
            default=9 / 16,
        )
        panes = [pane for pane in self.panes if not pane.isHidden()]
        width = min(pane.width() for pane in panes) - 4  # less the pane's margins
        if width <= 0:
            return  # not laid out yet
        rows = (
            2 if self.splitter.orientation() == Qt.Orientation.Vertical and len(panes) == 2 else 1
        )
        layout = self.layout()
        margins = layout.contentsMargins()
        outside = (
            self.toolbar.sizeHint().height()
            + self.shared_bar.sizeHint().height()
            + 3 * layout.spacing()
            + margins.top()
            + margins.bottom()
            + (self.splitter.handleWidth() if rows == 2 else 0)
        )
        room = (self.height() - outside) / rows - panes[0].chrome_height()
        height = max(int(min(width * aspect, room)), 60)
        for pane in self.panes:
            pane.stack.setFixedHeight(height)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_videos()

    def _place_overlay(self) -> None:
        """Scale B to cover A's frame, at the same position."""
        if None in self.playbacks:
            return
        info_a, info_b = (p.info for p in self.playbacks)
        self.overlay.setScale(info_a.width / info_b.width if info_b.width else 1.0)
        self.overlay.setPos(0, 0)

    def _toggle_follow(self, on: bool) -> None:
        for cam, playback in zip(self.follow_cams, self.playbacks, strict=True):
            if on and playback is not None:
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

    def _on_frame(self, i: int, playback: Playback, index: int, image) -> None:
        if playback is not self.playbacks[i]:
            return  # from a video since replaced
        if i == 0:
            self.panes[0].view.show_image(image)
            self.skeletons[0].set_frame(index)
            self.follow_cams[0].follow(index)
            self.ski_paths[0].set_frame(index)
        else:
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

    def _on_clip_position(self, i: int, playback: Playback, index: int) -> None:
        if playback is self.playbacks[i]:
            self.panes[i].timeline.set_position(index)
            self._update_labels()

    def _on_position(self, index: int) -> None:
        self.timeline.set_position(index)
        self._update_labels()

    def _update_all(self) -> None:
        names = [n for n in self.names if n]
        self.setWindowTitle("Side by side" + (f" - {' vs '.join(names)}" if names else ""))
        self.follow.setEnabled(any(cam.available for cam in self.follow_cams))
        if not self.follow.isEnabled():
            self.follow.setChecked(False)
        self.show_ski_paths.setEnabled(any(p.path is not None for p in self.ski_paths))
        if self.pair is None:
            self.nudge_label.clear()
        self._fit_videos()
        for i in range(2):
            self._update_clip_controls(i)
        self._update_labels()

    def _update_labels(self) -> None:
        pair = self.pair
        if pair is None:
            missing = [ROLES[i] for i, p in enumerate(self.playbacks) if p is None]
            self.position_label.setText(
                f"Open video {' and '.join(missing)} to play them in sync" if missing else ""
            )
        elif self._moved is not None:
            self.position_label.setText(
                f"{ROLES[self._moved]} moved on its own · Sync to line up these frames"
            )
        else:
            sync_name = self.sync_box.currentText() or "sync point"
            self.position_label.setText(f"{pair.t:+.2f} s from {sync_name}")
        overlay = self.overlay.isVisible()
        grey = muted().name()
        for i, pane in enumerate(self.panes):
            playback = self.playbacks[i]
            role = ROLES[i]
            if playback is None:
                pane.header.setText(f"<b>{role}</b> <span style='color:{grey}'>· no video</span>")
                continue
            info = playback.info
            clip_time = info.time_of(playback.index)
            state = ""
            if pair is not None and self._moved is None and not pair.in_clip(i):
                state = "  <i>(outside this clip)</i>"
            text = (
                f"<b>{role} · {self.names[i]}</b> &nbsp; {format_time(clip_time, 2)}"
                f" / {format_time(info.duration, 2)}{state}"
                f" &nbsp; <span style='color:{grey}'>{info.width}×{info.height} · "
                f"{info.average_fps:.3g} fps</span>"
            )
            if overlay and i == 0 and self.playbacks[1] is not None:
                text += f" &nbsp; <span>with <b>B · {self.names[1]}</b> overlaid</span>"
            pane.header.setText(text)

    def _update_clip_controls(self, i: int) -> None:
        pane, playback = self.panes[i], self.playbacks[i]
        pane.set_playing(playback is not None and playback.playing)
        if playback is not None:
            pane.speed_box.blockSignals(True)
            pane.speed_box.setCurrentIndex(SPEEDS.index(playback.speed))
            pane.speed_box.blockSignals(False)
        self._update_controls()

    def _update_controls(self) -> None:
        pair = self.pair
        if pair is not None:
            playing = pair.playing
        else:
            playing = any(p is not None and p.playing for p in self.playbacks)
        self.play_button.setText(
            "Play" if not playing else ("Pause ◀" if pair and pair.direction < 0 else "Pause")
        )
        name = "pause" if playing else "play"
        if self.play_button.property("skianalys_icon") != name:
            set_icon(self.play_button, name)
        for button in self.together_buttons:
            button.setEnabled(any(p is not None for p in self.playbacks))
        self.sync_button.setEnabled(pair is not None)
        for widget in self.sync_widgets:
            widget.setEnabled(pair is not None)
        if pair is not None:
            self.speed_box.blockSignals(True)
            self.speed_box.setCurrentIndex(SPEEDS.index(pair.speed))
            self.speed_box.blockSignals(False)

    def shutdown(self) -> None:
        """Stop playing and close both videos (before the page goes away)."""
        self._end_pair()
        for i, playback in enumerate(self.playbacks):
            if playback is not None:
                playback.close()
                self.playbacks[i] = None

    def closeEvent(self, event) -> None:  # shown on its own, e.g. in tests
        self.shutdown()
        super().closeEvent(event)
