from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLocale, QPoint, QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QUndoGroup
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.analysis.metrics import Metrics, graph_series
from skianalys.core.analysis.runs import analyse
from skianalys.core.analysis.turns import TurnStats, averages
from skianalys.core.csvexport import write_csv
from skianalys.core.pose.follow import typical_height
from skianalys.core.pose.processing import Pose, process
from skianalys.core.pose.ski_path import ski_path
from skianalys.core.pose.track import PoseTrack, load_track, pose_path
from skianalys.core.timing import split_table
from skianalys.core.video.motion import MIN_QUALITY
from skianalys.ui.angle_panel import AnglePanel
from skianalys.ui.annotations import TOOL_HINTS, AnnotationLayer
from skianalys.ui.annotations.toolbar import COLORS, DrawingToolBar, swatch
from skianalys.ui.banner import Banner
from skianalys.ui.compare_dialog import CompareDialog
from skianalys.ui.compare_view import CompareView
from skianalys.ui.document import ClipDocument
from skianalys.ui.export_video import ExportDialog, run_with_progress
from skianalys.ui.feedback_panel import FeedbackPanel
from skianalys.ui.follow_cam import FollowCam
from skianalys.ui.garmin_panel import GarminPanel
from skianalys.ui.icons import icon_button, refresh_icons, set_icon
from skianalys.ui.playback import SPEEDS, Playback
from skianalys.ui.player_widget import PlayerView
from skianalys.ui.pose_job import CameraJob, PoseJob
from skianalys.ui.pose_view import PickHandler, PoseOverlay, SkiPathOverlay
from skianalys.ui.render import FrameRenderer
from skianalys.ui.theme import apply_theme, muted
from skianalys.ui.timeline import Timeline, format_time
from skianalys.ui.timing_panel import TimingPanel
from skianalys.ui.turns_panel import TurnsPanel
from skianalys.ui.video_files import VIDEO_FILTER, dropped_videos
from skianalys.ui.welcome import WelcomePage

MAX_RECENT = 10
LAYOUT_VERSION = 1  # of the saved window layout (toolbars and panels)


def _speed_label(speed: float) -> str:
    return f"{speed:g}×"


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or QSettings("Skianalys", "Skianalys")
        self.setWindowTitle("Skianalys")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.playback: Playback | None = None
        self.document: ClipDocument | None = None
        self._guide = None  # the user guide window, once opened
        self.compare_view: CompareView | None = None  # the side by side page, while open
        self.layer: AnnotationLayer | None = None
        self.undo_group = QUndoGroup(self)

        self.view = PlayerView()
        self.banner = Banner(self.view)
        self.drawing_toolbar = DrawingToolBar(self)
        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self.drawing_toolbar)
        pb = self._with_playback
        self.play_button = icon_button(
            "play",
            "Play",
            "Play / pause (Space). L / J play forward / backwards",
            self._toggle_play,
        )
        self.transport_buttons = [
            icon_button(
                "first", "First frame", "First frame (Home)", pb(Playback.seek, 0)
            ),
            icon_button(
                "prev_frame", "Previous frame", "Previous frame (Left; Shift+Left: 10 frames)",
                pb(Playback.step, -1),
            ),
            self.play_button,
            icon_button(
                "next_frame", "Next frame", "Next frame (Right; Shift+Right: 10 frames)",
                pb(Playback.step, 1),
            ),
            icon_button("last", "Last frame", "Last frame (End)", self._seek_end),
        ]  # fmt: skip
        self.speed_box = QComboBox()
        self.speed_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for speed in SPEEDS:
            self.speed_box.addItem(_speed_label(speed), speed)
        self.speed_box.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_box.currentIndexChanged.connect(self._on_speed_box)
        self.speed_box.setToolTip("Playback speed (Up / Down)")
        self.loop_button = icon_button(
            "loop",
            "Loop",
            "Loop on / off (P). Set the loop with I (in) and O (out); X clears it",
            pb(Playback.toggle_loop),
        )
        self.loop_button.setCheckable(True)
        self.fullscreen_button = icon_button(
            "fullscreen", "Fullscreen", "Fullscreen (F11)", lambda: self.fullscreen_action.toggle()
        )
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._on_scrub)
        self.timeline.marker_moved.connect(self._move_marker)
        self.timeline.marker_menu_requested.connect(self._marker_menu)
        self.position_label = QLabel("")
        self.position_label.setTextFormat(Qt.TextFormat.RichText)
        self.position_label.setMinimumWidth(240)

        controls = QHBoxLayout()
        controls.setSpacing(2)
        for button in self.transport_buttons:
            controls.addWidget(button)
        controls.addSpacing(14)
        controls.addWidget(self.position_label)
        controls.addStretch()
        controls.addWidget(self.speed_box)
        controls.addWidget(self.loop_button)
        controls.addWidget(self.fullscreen_button)
        transport = QVBoxLayout()
        transport.setContentsMargins(8, 0, 8, 4)
        transport.setSpacing(0)
        transport.addWidget(self.timeline)
        transport.addLayout(controls)

        self.player_page = QWidget()
        layout = QVBoxLayout(self.player_page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view, 1)
        layout.addLayout(transport)
        self.welcome = WelcomePage()
        self.welcome.open_requested.connect(self.open_dialog)
        self.welcome.file_chosen.connect(self.open_video)
        self.welcome.guide_requested.connect(self.show_guide)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(self.player_page)
        self.setCentralWidget(self.stack)

        self.timing_panel = TimingPanel()
        self.timing_panel.seek_requested.connect(self._seek_paused)
        self.timing_panel.marker_menu_requested.connect(self._marker_menu)
        self.timing_panel.compare_requested.connect(self.compare_runs)
        self.timing_panel.export_requested.connect(self.export_timing)
        self.timing_panel.marker_requested.connect(self._add_marker)
        for edit in self.timing_panel.findChildren(QLineEdit):
            edit.returnPressed.connect(self.view.setFocus)  # Enter: back to the hotkeys
        self.timing_dock = QDockWidget("Timing", self)
        self.timing_dock.setObjectName("timing")
        self.timing_dock.setWidget(self.timing_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.timing_dock)
        self.garmin_panel = GarminPanel(self.settings)
        self.garmin_panel.seek_requested.connect(self._seek_paused)
        self.garmin_panel.message.connect(lambda msg: self.statusBar().showMessage(msg, 6000))
        self.garmin_dock = QDockWidget("Garmin", self)
        self.garmin_dock.setObjectName("garmin")
        self.garmin_dock.setWidget(self.garmin_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.garmin_dock)
        self.tabifyDockWidget(self.timing_dock, self.garmin_dock)
        self.garmin_dock.hide()
        self.garmin_panel.activate_requested.connect(self._show_garmin)

        self.feedback_panel = FeedbackPanel(self.settings)
        self.feedback_panel.seek_requested.connect(self._seek_paused)
        self.feedback_panel.loop_requested.connect(self._replay_feedback)
        self.feedback_panel.track_requested.connect(self.start_tracking)
        self.feedback_panel.message.connect(lambda msg: self.statusBar().showMessage(msg, 12000))
        self.feedback_dock = QDockWidget("Feedback", self)
        self.feedback_dock.setObjectName("feedback")
        self.feedback_dock.setWidget(self.feedback_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.feedback_dock)
        self.tabifyDockWidget(self.timing_dock, self.feedback_dock)
        self.feedback_dock.hide()


        self.pose: Pose | None = None
        self.pose_job: PoseJob | None = None
        self._picking: PickHandler | None = None
        self.pose_overlay = PoseOverlay(self.view.scene())
        self.follow_cam = FollowCam(self.view)
        self.track: PoseTrack | None = None  # the saved tracking (with camera motion)
        self.ski_overlay = SkiPathOverlay(self.view.scene())
        self.ski_overlay.set_mode(str(self.settings.value("ski_path/mode", "trail")))
        self.view.panned.connect(lambda: self._stop_follow("you moved the view"))
        self.view.zoomed.connect(  # keep the skier centred when zooming with the wheel
            lambda: self.follow_cam.follow(self.playback.shown_index if self.playback else 0)
        )
        self.angle_panel = AnglePanel()
        self.angle_panel.seek_requested.connect(self._seek_paused)
        self.angle_dock = QDockWidget("Angles", self)
        self.angle_dock.setObjectName("angles")
        self.angle_dock.setWidget(self.angle_panel)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.angle_dock)
        self.angle_dock.hide()  # shown once a clip is tracked
        self.metrics: Metrics | None = None
        self.turn_stats: list[TurnStats] = []
        self._times = np.zeros(0)  # clip time of every frame
        self._verticals: list = []  # the vertical references the metrics were computed with
        self.turns_panel = TurnsPanel()
        self.turns_panel.seek_requested.connect(self._seek_paused)
        self.turns_panel.export_requested.connect(self.export_turns)
        self.turns_dock = QDockWidget("Turns", self)
        self.turns_dock.setObjectName("turns")
        self.turns_dock.setWidget(self.turns_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.turns_dock)
        self.tabifyDockWidget(self.timing_dock, self.turns_dock)
        self.timing_dock.raise_()
        self.clip_label = QLabel()  # the clip's format, small, at the right
        self.statusBar().addPermanentWidget(self.clip_label)
        self.progress_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(220)
        self.progress_cancel = QPushButton("Cancel")
        self.progress_cancel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.progress_cancel.clicked.connect(self._cancel_tracking)
        for widget in (self.progress_label, self.progress_bar, self.progress_cancel):
            self.statusBar().addPermanentWidget(widget)
            widget.hide()

        self._create_menus()
        self._create_toolbar()
        self._group_single_video_actions()
        self.resizeDocks([self.timing_dock], [380], Qt.Orientation.Horizontal)
        self._default_layout = self.saveState(LAYOUT_VERSION)
        geometry = self.settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        layout_state = self.settings.value("window_state")
        if layout_state is not None:
            self.restoreState(layout_state, LAYOUT_VERSION)
        self._layout = None  # the panels' layout, kept while the video page doesn't show
        self._windowed_layout = None  # the panels' layout, kept during fullscreen
        self._angles_after_fullscreen = False  # tracked in fullscreen: show the Angles after it
        self._show_page(self.welcome)
        self._update_controls()

    def _show_garmin(self) -> None:
        self.garmin_dock.show()
        self.garmin_dock.raise_()

    def _with_playback(self, method: Callable[..., None], *args) -> Callable[[], None]:
        """Slot that calls ``method(playback, *args)`` if a clip is open."""

        def slot() -> None:
            if self.playback:
                method(self.playback, *args)

        return slot

    # --- menus ---------------------------------------------------------------------------

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.open_action = self._add_action(
            file_menu, "&Open video...", QKeySequence.StandardKey.Open, self.open_dialog
        )
        self.recent_menu = file_menu.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.close_action = self._add_action(
            file_menu, "C&lose video", QKeySequence("Ctrl+W"), self.close_video
        )
        self.import_garmin_action = self._add_action(
            file_menu, "Import Garmin session…", QKeySequence(), self.garmin_panel.import_dialog
        )
        file_menu.addSeparator()
        self.export_action = self._add_action(
            file_menu, "&Export video...", QKeySequence("Ctrl+E"), self.export_video
        )
        self.save_snapshot_action = self._add_action(
            file_menu, "Save &snapshot...", QKeySequence("Ctrl+Shift+S"), self.save_snapshot
        )
        self.copy_snapshot_action = self._add_action(
            file_menu, "&Copy snapshot", QKeySequence("Ctrl+Shift+C"), self.copy_snapshot
        )
        file_menu.addSeparator()
        self.quit_action = self._add_action(
            file_menu, "&Quit", QKeySequence.StandardKey.Quit, self.close
        )

        edit_menu = self.menuBar().addMenu("&Edit")
        undo = self.undo_group.createUndoAction(self, "&Undo")
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        redo = self.undo_group.createRedoAction(self, "&Redo")
        redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        edit_menu.addActions([undo, redo])
        edit_menu.addSeparator()
        delete = self._add_action(
            edit_menu, "&Delete drawing or marker", QKeySequence.StandardKey.Delete, self._delete
        )
        delete.setShortcuts([QKeySequence.StandardKey.Delete, QKeySequence("Backspace")])
        self._add_action(edit_menu, "Cancel / deselect", QKeySequence("Esc"), self._escape)

        pb = self._with_playback
        play_menu = self.menuBar().addMenu("&Playback")
        for text, key, slot in [
            ("Play / pause", "Space", self._toggle_play),
            ("Play forward (again: faster)", "L", pb(Playback.forward)),
            ("Pause", "K", pb(Playback.pause)),
            ("Play backwards (again: faster)", "J", pb(Playback.reverse)),
            ("Faster", "Up", pb(Playback.faster)),
            ("Slower", "Down", pb(Playback.slower)),
            (None, None, None),
            ("Next frame", "Right", pb(Playback.step, 1)),
            ("Previous frame", "Left", pb(Playback.step, -1)),
            ("Forward 10 frames", "Shift+Right", pb(Playback.step, 10)),
            ("Back 10 frames", "Shift+Left", pb(Playback.step, -10)),
            ("First frame", "Home", pb(Playback.seek, 0)),
            ("Last frame", "End", self._seek_end),
            (None, None, None),
            ("Set loop in", "I", pb(Playback.set_loop_in)),
            ("Set loop out", "O", pb(Playback.set_loop_out)),
            ("Loop on / off", "P", pb(Playback.toggle_loop)),
            ("Clear loop", "X", pb(Playback.clear_loop)),
        ]:
            if text is None:
                play_menu.addSeparator()
            else:
                self._add_action(play_menu, text, QKeySequence(key), slot)

        timing_menu = self.menuBar().addMenu("&Timing")
        self.clip_actions = [
            self.close_action,
            self.import_garmin_action,
            self.export_action,
            self.save_snapshot_action,
            self.copy_snapshot_action,
        ]  # these need an open clip
        for text, key, kind in [
            ("Mark start", "S", "start"),
            ("Mark gate (numbered automatically)", "G", "gate"),
            ("Mark finish", "F", "finish"),
            ("Mark edge change", "E", "edge"),
            ("Mark (free label)", "M", "mark"),
        ]:
            self.clip_actions.append(
                self._add_action(
                    timing_menu,
                    text,
                    QKeySequence(key),
                    lambda _=False, k=kind: self._add_marker(k),
                )
            )
        timing_menu.addSeparator()
        self._add_action(
            timing_menu, "Previous marker", QKeySequence("Ctrl+Left"), lambda: self._jump_marker(-1)
        )
        self._add_action(
            timing_menu, "Next marker", QKeySequence("Ctrl+Right"), lambda: self._jump_marker(1)
        )
        timing_menu.addSeparator()
        self.compare_action = self._add_action(
            timing_menu, "Compare runs...", QKeySequence("Ctrl+R"), self.compare_runs
        )
        self.side_action = self._add_action(
            timing_menu, "Side by side...", QKeySequence("Ctrl+Shift+R"), self.side_by_side
        )
        self.clip_actions += [
            self.compare_action,
            self._add_action(
                timing_menu, "Export timing as CSV...", QKeySequence(), self.export_timing
            ),
        ]

        analysis_menu = self.menuBar().addMenu("&Analysis")
        self.feedback_action = self._add_action(
            analysis_menu, "Feedback…", QKeySequence(), self.show_feedback
        )
        self.clip_actions.append(self.feedback_action)
        self.track_action = self._add_action(
            analysis_menu, "Track skier...", QKeySequence("T"), self.start_tracking
        )
        self.clip_actions.append(self.track_action)
        self.skeleton_action = self._add_action(
            analysis_menu, "Show skeleton", QKeySequence("B"), lambda: None
        )
        self.skeleton_action.setCheckable(True)
        self.skeleton_action.setChecked(True)
        self.skeleton_action.setEnabled(False)  # until a tracked clip is open
        self.skeleton_action.toggled.connect(self.pose_overlay.set_visible)
        self.ski_action = self._add_action(
            analysis_menu, "Show ski path", QKeySequence("R"), lambda: None
        )
        self.ski_action.setCheckable(True)
        self.ski_action.setEnabled(False)
        self.ski_action.toggled.connect(self._toggle_ski_path)
        self.ski_style_menu = style_menu = analysis_menu.addMenu("Ski path style")
        style_group = QActionGroup(self)
        self.ski_mode_actions = {}
        for mode, text in (("trail", "Trail (last 2 seconds)"), ("whole", "Whole run")):
            action = style_menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(self.ski_overlay.mode == mode)
            action.triggered.connect(lambda _=False, m=mode: self._set_ski_mode(m))
            style_group.addAction(action)
            self.ski_mode_actions[mode] = action
        self.delete_pose_action = self._add_action(
            analysis_menu, "Delete tracking...", QKeySequence(), self.delete_tracking
        )
        self.delete_pose_action.setEnabled(False)
        analysis_menu.addSeparator()
        self._add_action(
            analysis_menu, "Export metrics per frame as CSV...", QKeySequence(), self.export_metrics
        )
        self._add_action(analysis_menu, "Export turns as CSV...", QKeySequence(), self.export_turns)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self.timing_dock.toggleViewAction())
        view_menu.addAction(self.angle_dock.toggleViewAction())
        view_menu.addAction(self.turns_dock.toggleViewAction())
        view_menu.addAction(self.garmin_dock.toggleViewAction())
        view_menu.addAction(self.feedback_dock.toggleViewAction())
        view_menu.addAction(self.drawing_toolbar.toggleViewAction())
        self.reset_layout_action = view_menu.addAction("Reset panel layout", self.reset_layout)
        self.dark_action = view_menu.addAction("Dark theme")
        self.dark_action.setCheckable(True)
        self.dark_action.setChecked(self.settings.value("theme", "dark") == "dark")
        self.dark_action.toggled.connect(self._set_dark)
        view_menu.addSeparator()
        self._add_action(view_menu, "Fit to window", QKeySequence("Ctrl+0"), self._fit_view)
        self.follow_action = self._add_action(
            view_menu, "Follow skier (zoomed in)", QKeySequence("C"), lambda: None
        )
        self.follow_action.setCheckable(True)
        self.follow_action.setEnabled(False)
        self.follow_action.toggled.connect(self._set_follow)
        self.fullscreen_action = self._add_action(
            view_menu, "Fullscreen", QKeySequence("F11"), lambda: None
        )
        self.fullscreen_action.setCheckable(True)
        self.fullscreen_action.toggled.connect(self._set_fullscreen)
        self.clip_actions.append(self.fullscreen_action)
        self._add_action(
            view_menu, "Zoom in", QKeySequence.StandardKey.ZoomIn, lambda: self.view.zoom_by(1.5)
        )
        self._add_action(
            view_menu,
            "Zoom out",
            QKeySequence.StandardKey.ZoomOut,
            lambda: self.view.zoom_by(1 / 1.5),
        )

        self.help_menu = help_menu = self.menuBar().addMenu("&Help")  # last, by convention
        self.guide_action = self._add_action(
            help_menu, "&User guide", QKeySequence("F1"), self.show_guide
        )
        help_menu.addSeparator()
        self._add_action(help_menu, "&About Skianalys", QKeySequence(), self.show_about)

    def _create_toolbar(self) -> None:
        """The main features, with icons, short names and tooltips that say what they do
        and their key. They are the same actions as in the menus."""
        bar = QToolBar("Main toolbar", self)
        bar.setObjectName("main")
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        items = [
            (self.open_action, "open", "Open", "Open a video (Ctrl+O)"),
            None,
            (self.track_action, "track", "Track skier",
             "Track the skier (T): click them on a clear frame, tracking then runs in the "
             "background. Gives the skeleton, angles, turns and ski path"),
            (self.feedback_action, "feedback", "Feedback",
             "Review GS/SL evidence and coaching feedback. Cloud analysis is opt-in"),
            (self.skeleton_action, "skeleton", "Skeleton", "Show the skeleton (B)"),
            (self.ski_action, "ski_path", "Ski path",
             "Show the line the skis take on the snow (R). Arrow: trail or whole run"),
            (self.follow_action, "follow", "Follow",
             "Zoom in and follow the skier (C). Dragging the view stops it"),
            None,
            (self.compare_action, "compare", "Compare runs",
             "Compare the timing of the runs in this folder (Ctrl+R)"),
            (self.side_action, "side_by_side", "Side by side",
             "Two videos next to each other: play each on its own, or sync them and "
             "play both together (Ctrl+Shift+R)"),
            None,
            (self.copy_snapshot_action, "snapshot", "Snapshot",
             "Copy the frame on screen, with drawings and overlays, to paste anywhere "
             "(Ctrl+Shift+C). Arrow: save as a file"),
            (self.export_action, "export", "Export video",
             "Save an MP4 with the skeleton and caption, e.g. in slow motion (Ctrl+E)"),
        ]  # fmt: skip
        for item in items:
            if item is None:
                bar.addSeparator()
                continue
            action, icon, short, tip = item
            set_icon(action, icon)
            action.setIconText(short)
            action.setToolTip(tip)
            bar.addAction(action)
        snapshot_menu = QMenu(self)
        snapshot_menu.addActions([self.copy_snapshot_action, self.save_snapshot_action])
        for action, menu in (
            (self.copy_snapshot_action, snapshot_menu),
            (self.ski_action, self.ski_style_menu),
        ):
            button = bar.widgetForAction(action)
            button.setMenu(menu)
            button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        set_icon(self.guide_action, "help")
        self.guide_action.setIconText("Guide")
        self.guide_action.setToolTip("The user guide (F1)")
        bar.addAction(self.guide_action)
        self.main_toolbar = bar
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)

    def _group_single_video_actions(self) -> None:
        """The menu actions that work on the single video: off while side by side shows,
        so its keys (Space, arrows, ...) are its own."""
        keep = {
            self.open_action, self.recent_menu.menuAction(), self.quit_action,
            self.compare_action, self.side_action, self.reset_layout_action,
            self.dark_action, *self.help_menu.actions(),
        }  # fmt: skip
        self.single_video_actions = QActionGroup(self)
        self.single_video_actions.setExclusionPolicy(QActionGroup.ExclusionPolicy.None_)
        for menu_action in self.menuBar().actions():
            for action in menu_action.menu().actions():
                if action not in keep and not action.isSeparator() and action.menu() is None:
                    self.single_video_actions.addAction(action)

    def _add_action(self, menu: QMenu, text: str, shortcut, slot) -> QAction:
        # Window-wide (the default context), not application-wide: keys typed into a
        # dialog, like the text tool's, must not trigger playback shortcuts.
        action = QAction(text, self)
        action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # --- recent files --------------------------------------------------------------------

    def recent_files(self) -> list[str]:
        value = self.settings.value("recent_files", [])
        if isinstance(value, str):  # QSettings returns a bare string for one-item lists
            value = [value]
        return [str(v) for v in value or []]

    def _remember(self, path: Path) -> None:
        files = [str(path)] + [f for f in self.recent_files() if Path(f) != path]
        self.settings.setValue("recent_files", files[:MAX_RECENT])
        self.settings.setValue("last_dir", str(path.parent))

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        files = self.recent_files()
        for f in files:
            action = self.recent_menu.addAction(Path(f).name)
            action.setToolTip(f)
            action.setEnabled(Path(f).exists())
            action.triggered.connect(lambda _=False, f=f: self.open_video(f))
        if files:
            self.recent_menu.addSeparator()
            self.recent_menu.addAction(
                "Clear list", lambda: self.settings.setValue("recent_files", [])
            )
        else:
            self.recent_menu.addAction("(empty)").setEnabled(False)

    # --- opening -------------------------------------------------------------------------

    def open_dialog(self) -> None:
        start = str(self.settings.value("last_dir", ""))
        path, _ = QFileDialog.getOpenFileName(self, "Open video", start, VIDEO_FILTER)
        if path:
            self.open_video(path)

    def open_video(self, path: str | Path) -> None:
        path = Path(path)
        try:
            playback = Playback(path, self)
        except Exception as exc:  # show any probe/decode failure to the user
            QMessageBox.critical(self, "Could not open video", f"{path}\n\n{exc}")
            return
        self.close_compare()
        if self.playback:
            self._stop_follow()
            self.playback.close()
            self.playback.deleteLater()
        self.playback = playback
        playback.frame_shown.connect(self._on_frame_shown)
        playback.position_changed.connect(self.timeline.set_position)
        playback.state_changed.connect(self._update_controls)
        self._show_page(self.player_page)  # first: loading the tracking may show the Angles

        info = playback.info
        self.timeline.set_clip(info)  # before the document: this clears the markers
        self._open_document(path)
        playback.set_speed(self.speed_box.currentData())
        self._remember(path)
        vfr = " · variable frame rate" if info.is_vfr else ""
        self.clip_label.setText(
            f"{info.width}×{info.height} · {info.average_fps:.3g} fps · "
            f"{format_time(info.duration, 1)}{vfr}"
        )
        self.clip_label.setStyleSheet(f"color: {muted().name()};")
        self._update_controls()

    def close_video(self) -> None:
        """Back to the start page (the clip's data is saved already)."""
        if not self.playback:
            return
        self._stop_follow()
        if self._picking:
            self._end_pick()
        self._close_document()
        self.playback.close()
        self.playback.deleteLater()
        self.playback = None
        self.timeline.set_clip(None)
        self.position_label.clear()
        self.clip_label.clear()
        self._show_page(self.welcome)
        self._update_controls()

    def _show_page(self, page: QWidget) -> None:
        """The start page, the video, or side by side. The panels and drawing tools
        belong to the video: they are put away meanwhile and come back as they were."""
        self.fullscreen_action.setChecked(False)  # first: it has put the panels away too
        if page is not self.player_page and self._layout is None:
            self._layout = self.saveState(LAYOUT_VERSION)
            self._hide_panels()
        if page is self.welcome:
            self.welcome.set_recent(self.recent_files())
        self.stack.setCurrentWidget(page)
        if page is self.player_page:
            if self._layout is not None:
                self.restoreState(self._layout, LAYOUT_VERSION)
                self._layout = None
            self.view.setFocus()
        for action in self.clip_actions:
            action.setEnabled(self.playback is not None)
        side_by_side = page is self.compare_view
        self.single_video_actions.setEnabled(not side_by_side)
        # Its toolbar would be all greyed out there: the room goes to the videos instead.
        self.main_toolbar.setVisible(not side_by_side)
        self.statusBar().setVisible(not side_by_side)
        self._update_title()

    def _hide_panels(self) -> None:
        for widget in (self.timing_dock, self.turns_dock, self.angle_dock,
                       self.garmin_dock, self.feedback_dock, self.drawing_toolbar):
            widget.hide()

    def _set_fullscreen(self, on: bool) -> None:
        """Only the video and its controls, on the whole screen. Toggling the state flag
        keeps a maximized window maximized afterwards, which showFullScreen() wouldn't."""
        # A hidden menu bar or toolbar turns its actions' keys off: the window keeps them on.
        keys = [a for menu in self.menuBar().actions() for a in menu.menu().actions()]
        keys += self.drawing_toolbar.tool_actions.values()
        if on:
            self._windowed_layout = self.saveState(LAYOUT_VERSION)
            self._hide_panels()
            self.main_toolbar.hide()
            self.menuBar().hide()
            self.statusBar().hide()
            self.addActions(keys)
            self.setWindowState(self.windowState() | Qt.WindowState.WindowFullScreen)
            self.view.setFocus()  # a hidden panel may have had it
            self.banner.show_message("<b>Fullscreen</b> · F11 or Esc leaves it", 2500, bottom=True)
        else:
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowFullScreen)
            for action in keys:
                self.removeAction(action)
            self.menuBar().show()
            self.statusBar().show()
            self.restoreState(self._windowed_layout, LAYOUT_VERSION)
            self._windowed_layout = None
            if self._angles_after_fullscreen:
                self._angles_after_fullscreen = False
                self._show_angles()
        set_icon(self.fullscreen_button, "fullscreen_exit" if on else "fullscreen")
        self.fullscreen_button.setText("Leave fullscreen" if on else "Fullscreen")
        self.fullscreen_button.setToolTip(
            "Leave fullscreen (F11 or Esc)" if on else "Fullscreen (F11)"
        )

    def _compare_fullscreen(self, on: bool) -> None:
        """Side by side in fullscreen: the whole screen, no menu bar. Its keys are the
        page's own actions, so they keep working."""
        self.menuBar().setVisible(not on)
        state = self.windowState()
        full = Qt.WindowState.WindowFullScreen
        self.setWindowState(state | full if on else state & ~full)

    def _update_title(self) -> None:
        page = self.stack.currentWidget()
        if page is self.compare_view:
            self.setWindowTitle(f"Skianalys - {self.compare_view.windowTitle()}")
        elif page is self.player_page and self.playback:
            self.setWindowTitle(f"Skianalys - {self.playback.info.path.name}")
        else:
            self.setWindowTitle("Skianalys")

    def reset_layout(self) -> None:
        """Panels and toolbars back where they started."""
        if self.stack.currentWidget() is not self.player_page:
            self._layout = self._default_layout
        else:
            self.restoreState(self._default_layout, LAYOUT_VERSION)
            if self.pose is not None:
                self.angle_dock.show()

    def _open_document(self, path: Path) -> None:
        self._close_document()
        document = ClipDocument(path, self.playback.info, self)
        layer = AnnotationLayer(self.view, document, self)
        self.document, self.layer = document, layer
        self.view.input_handler = layer
        self.undo_group.addStack(document.undo_stack)
        self.undo_group.setActiveStack(document.undo_stack)
        layer.context_menu_requested.connect(self._drawing_menu)
        layer.changed.connect(self._on_drawings_changed)
        layer.tool_changed.connect(lambda tool: self.statusBar().showMessage(TOOL_HINTS[tool]))
        document.save_failed.connect(lambda msg: self.statusBar().showMessage(msg, 10000))
        document.markers_changed.connect(self._on_markers_changed)
        self.drawing_toolbar.set_layer(layer)
        self.timing_panel.set_document(document)
        self.garmin_panel.set_document(document)
        self.feedback_panel.set_document(document)
        document.run_changed.connect(self.feedback_panel.invalidate)
        if document.data.garmin is not None or self.garmin_panel.sessions:
            self._show_garmin()
        self.timeline.set_markers(document.data.markers)
        self._load_pose(path)
        if document.load_error:
            QMessageBox.warning(self, "Saved data", document.load_error)

    def _close_document(self) -> None:
        self.feedback_panel.set_document(None)
        self.garmin_panel.set_document(None)
        if self.layer:
            self.layer.close()
            self.layer.deleteLater()
        if self.document:
            self.document.close()
            self.undo_group.removeStack(self.document.undo_stack)
            self.document.deleteLater()
        self.document = self.layer = None
        self._picking = None
        self.view.input_handler = None
        self.drawing_toolbar.set_layer(None)
        self.timing_panel.set_document(None)
        self._set_pose(None)

    def dragEnterEvent(self, event) -> None:
        if dropped_videos(event.mimeData()):
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        if dropped_videos(event.mimeData()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        """One video opens here; two open side by side (where side by side shows, the
        videos go in its empty slots)."""
        paths = dropped_videos(event.mimeData())
        if not paths:
            return
        event.acceptProposedAction()
        if self.compare_view is not None:
            self.compare_view.load_dropped(paths)
        elif len(paths) == 1:
            self.open_video(paths[0])
        else:
            self.open_compare(paths[0], paths[1])

    # --- playback wiring -----------------------------------------------------------------

    def _toggle_play(self) -> None:
        if self.playback:
            self.playback.toggle()

    def _seek_end(self) -> None:
        if self.playback:
            self.playback.seek(self.playback.last)

    def _on_scrub(self, index: int) -> None:
        if self.playback:
            self.playback.pause()
            self.playback.seek(index)

    def _on_speed_box(self) -> None:
        if self.playback:
            self.playback.set_speed(self.speed_box.currentData())

    def _on_frame_shown(self, index: int, image) -> None:
        if self.layer:
            self.layer.set_frame(index)
        self.timing_panel.show_frame(index)
        self.garmin_panel.show_frame(index)
        self.pose_overlay.set_frame(index)
        self.ski_overlay.set_frame(index)
        self.angle_panel.set_frame(index)
        self.view.show_image(image)
        if self.follow_cam.on:
            if self.view.zoom <= 1.0:  # fitted again (e.g. double-click): nothing to follow
                self._stop_follow()
            else:
                self.follow_cam.follow(index)
        info = self.playback.info
        self.position_label.setText(
            f"<b>{format_time(info.time_of(index), 2)}</b> / {format_time(info.duration, 2)}"
            f"&nbsp;&nbsp;&nbsp;<span style='color:{muted().name()}'>"
            f"frame {index + 1} / {info.frame_count}</span>"
        )

    def _update_controls(self) -> None:
        pb = self.playback
        for widget in (*self.transport_buttons, self.speed_box, self.loop_button,
                       self.fullscreen_button, self.timeline):
            widget.setEnabled(pb is not None)
        if pb is None:
            return
        if pb.playing:
            self.play_button.setText("Pause" if pb.direction > 0 else "Pause ◀")
        else:
            self.play_button.setText("Play")
        playing = "pause" if pb.playing else "play"
        if self.play_button.property("skianalys_icon") != playing:
            set_icon(self.play_button, playing)
        self.speed_box.blockSignals(True)
        self.speed_box.setCurrentIndex(SPEEDS.index(pb.speed))
        self.speed_box.blockSignals(False)
        has_loop = pb.loop_in is not None and pb.loop_out is not None
        self.loop_button.setEnabled(has_loop)
        self.loop_button.setChecked(pb.loop_enabled)
        self.timeline.set_loop(pb.loop_in, pb.loop_out, pb.loop_enabled)
        self.feedback_panel.set_loop_range((pb.loop_in, pb.loop_out) if has_loop else None)

    # --- drawings -----------------------------------------------------------------------

    def _delete(self) -> None:
        """Delete the selected drawing, or else the marker(s) on the current frame."""
        if self.layer and self.layer.selected() is not None:
            self.layer.delete_selected()
        elif self.document and self.playback:
            markers = self.document.markers_at(self.playback.shown_index)
            if markers:
                stack = self.document.undo_stack
                stack.beginMacro("Delete markers")
                for marker in markers:
                    self.document.delete_marker(marker)
                stack.endMacro()

    def _escape(self) -> None:
        if self._picking:
            self._end_pick("Tracking cancelled")
        elif not (self.layer and self.layer.escape()):
            self.fullscreen_action.setChecked(False)  # nothing to cancel

    def _drawing_menu(self, drawing_id: str, global_pos: QPoint) -> None:
        layer, pb = self.layer, self.playback
        drawing = layer.data.drawing(drawing_id) if layer else None
        if drawing is None or pb is None:
            return
        menu = QMenu(self)
        color_menu = menu.addMenu("Colour")
        for name, color in COLORS:
            action = color_menu.addAction(swatch(color), name)
            action.triggered.connect(lambda _=False, c=color: layer.set_style(color=c))
        if drawing.kind == "text":
            menu.addAction("Edit text...", lambda: layer.edit_text(drawing))
        menu.addSeparator()
        menu.addAction("Delete", layer.delete_selected)
        menu.exec(global_pos)

    # --- timing markers -------------------------------------------------------------------

    def _seek_paused(self, frame: int) -> None:
        if self.playback:
            self.playback.pause()
            self.playback.seek(frame)

    def _on_markers_changed(self) -> None:
        if self.document:
            self.timeline.set_markers(self.document.data.markers)
            self._update_analysis()  # edge change markers decide the turns
            self.timing_panel.show_frame(self.playback.shown_index if self.playback else 0)

    def _add_marker(self, kind: str) -> None:
        """Mark the frame on screen. Works while playing, e.g. tapping G in slow motion."""
        if not (self.document and self.playback and self.playback.shown_index >= 0):
            return
        frame = self.playback.shown_index
        marker = self.document.add_marker(kind, frame)
        if marker is None:
            self.statusBar().showMessage("That marker is already on this frame", 4000)
        else:
            t = format_time(marker.time, 2)
            self.statusBar().showMessage(f"{marker.name} at {t} (frame {frame + 1})", 4000)
            self.banner.show_message(f"<b>{marker.name}</b> at {t}", 1500, bottom=True)

    def _jump_marker(self, direction: int) -> None:
        if not (self.document and self.playback):
            return
        here = self.playback.shown_index
        frames = sorted({m.frame for m in self.document.data.markers})
        if direction > 0:
            target = next((f for f in frames if f > here), None)
        else:
            target = next((f for f in reversed(frames) if f < here), None)
        if target is not None:
            self._seek_paused(target)

    def _move_marker(self, marker_id: str, frame: int) -> None:
        marker = self.document.data.marker(marker_id) if self.document else None
        if marker:
            self.document.move_marker(marker, frame)

    def _marker_menu(self, marker_id: str, global_pos: QPoint) -> None:
        doc, pb = self.document, self.playback
        marker = doc.data.marker(marker_id) if doc else None
        if marker is None or pb is None:
            return
        menu = QMenu(self)
        menu.addAction(f"Go to {marker.name.lower()}", lambda: self._seek_paused(marker.frame))
        here = pb.shown_index
        move = menu.addAction(
            f"Move to this frame ({here + 1})", lambda: doc.move_marker(marker, here)
        )
        move.setEnabled(here != marker.frame)
        if marker.kind == "gate":
            menu.addAction("Set gate number...", lambda: self._renumber(marker))
        if marker.kind == "mark":
            menu.addAction("Rename...", lambda: self._rename(marker))
        menu.addSeparator()
        menu.addAction("Delete", lambda: doc.delete_marker(marker))
        menu.exec(global_pos)

    def _renumber(self, marker) -> None:
        number, ok = QInputDialog.getInt(
            self,
            "Gate number",
            "Course gate number for this gate.\nThe gates after it are numbered on from it.",
            marker.gate or 1,
            1,
            999,
        )
        if ok and self.document:
            self.document.renumber_gates(marker, number)

    def _rename(self, marker) -> None:
        label, ok = QInputDialog.getText(self, "Rename mark", "Label:", text=marker.label)
        if ok and self.document:
            self.document.rename_marker(marker, label.strip())

    def compare_runs(self) -> None:
        if not self.document:
            QMessageBox.information(self, "Compare runs", "Open a video from the folder first.")
            return
        self.document.save()  # the dialog reads the files in the folder
        path = self.document.video_path
        dialog = CompareDialog(path.parent, path, self)
        dialog.exec()
        if dialog.side_by_side:
            self.open_compare(*dialog.side_by_side)

    def side_by_side(self) -> None:
        """Two video slots: the open video (if any) in A, B empty to drop or open one."""
        if self.compare_view is None:
            self.open_compare(self.document.video_path if self.document else None, None)

    def open_compare(self, path_a: Path | None = None, path_b: Path | None = None) -> CompareView:
        """Show the side by side page, with these videos in slots A and B."""
        if self.document:
            self.document.save()  # side by side reads the saved markers
        if self.playback:
            self.playback.pause()
        view = self.compare_view
        if view is None:
            view = self.compare_view = CompareView()
            view.close_requested.connect(self.close_compare)
            view.fullscreen_changed.connect(self._compare_fullscreen)
            view.windowTitleChanged.connect(self._update_title)
            self.stack.addWidget(view)
            self.menuBar().insertMenu(self.help_menu.menuAction(), view.menu)
            self.statusBar().clearMessage()  # e.g. a drawing tool hint for the video
            self._show_page(view)
        for i, path in enumerate((path_a, path_b)):
            if path is not None:
                view.load(i, path)  # says so if it can't be read
        return view

    def close_compare(self) -> None:
        """Back from side by side to the video (or the start page); its videos close."""
        view = self.compare_view
        if view is None:
            return
        view.set_fullscreen(False)  # the window comes back first
        self.compare_view = None
        self.menuBar().removeAction(view.menu.menuAction())
        self._show_page(self.player_page if self.playback else self.welcome)
        self.stack.removeWidget(view)
        view.shutdown()
        view.deleteLater()

    def export_timing(self) -> None:
        if not (self.document and self.document.data.markers):
            QMessageBox.information(self, "Export timing", "This clip has no timing markers yet.")
            return
        doc = self.document
        default = str(doc.video_path.with_name(doc.video_path.stem + " timing.csv"))
        path, _ = QFileDialog.getSaveFileName(self, "Export timing", default, "CSV (*.csv)")
        if not path:
            return
        rows = [
            [row.marker.name, row.marker.frame + 1, row.marker.time, row.split, row.elapsed]
            for row in split_table(doc.data.markers)
        ]
        header = ["Marker", "Frame", "Time (s)", "Split / turn (s)", "Elapsed (s)"]
        write_csv(path, header, rows, decimal_point=QLocale().decimalPoint())
        self.statusBar().showMessage(f"Saved {path}", 6000)

    # --- body tracking --------------------------------------------------------------------

    def start_tracking(self) -> None:
        """Ask for a click on the skier; tracking then runs in the background."""
        if not (self.document and self.playback):
            return
        if self.pose_job is not None:
            QMessageBox.information(self, "Track skier", "Tracking is already running.")
            return
        if self.pose is not None:
            answer = QMessageBox.question(
                self, "Track skier", "This clip is already tracked. Track again and replace it?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.playback.pause()
        self._picking = PickHandler(self._on_pick, lambda: self._end_pick("Tracking cancelled"))
        self.view.input_handler = self._picking
        self.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
        self.statusBar().showMessage(
            "Click the skier to track (on a frame where they are clearly visible). "
            "Esc or right-click cancels."
        )
        self.banner.show_message(
            "<b>Click the skier</b> you want to track<br>"
            "Step to a frame where they are clearly visible first if needed · "
            "Esc or right-click cancels"
        )

    def _end_pick(self, message: str = "") -> None:
        self._picking = None
        self.banner.clear()
        self.view.input_handler = self.layer
        if self.layer:
            self.layer.set_tool(self.layer.tool)  # restores its cursor
        if message:
            self.statusBar().showMessage(message, 4000)

    def _on_pick(self, pos) -> None:
        self._end_pick()
        job = PoseJob(self.document.video_path, self.playback.shown_index, (pos.x(), pos.y()), self)
        job.progress.connect(self._on_pose_progress)
        job.succeeded.connect(self._on_pose_done)
        job.failed.connect(self._on_pose_failed)
        job.finished.connect(job.deleteLater)
        self.pose_job = job
        self._show_progress(True)
        self._on_pose_progress("Starting", 0, 0)
        job.start()

    def _show_progress(self, visible: bool) -> None:
        for widget in (self.progress_label, self.progress_bar, self.progress_cancel):
            widget.setVisible(visible)

    def _on_pose_progress(self, text: str, done: int, total: int) -> None:
        self.progress_label.setText(text)
        self.progress_bar.setRange(0, total)  # 0..0 shows a busy indicator
        self.progress_bar.setValue(done)

    def _cancel_tracking(self) -> None:
        if self.pose_job:
            self.pose_job.cancel()
            self.progress_label.setText("Cancelling...")

    def _on_pose_done(self, track: PoseTrack) -> None:
        video = self.pose_job.video if self.pose_job else None
        self.pose_job = None
        self._show_progress(False)
        if self.document and self.document.video_path == video:
            self._set_pose(track)
        seconds = track.meta.get("seconds", 0)
        self.statusBar().showMessage(
            f"Tracked the skier in {track.coverage:.0%} of frames ({seconds:.0f} s)", 8000
        )
        if self.document and self.document.video_path == video:
            self.banner.show_message(
                "<b>Tracking done</b>: skeleton, angles and turns are ready · R shows the ski path",
                4000,
                bottom=True,
            )

    def _on_pose_failed(self, message: str) -> None:
        self.pose_job = None
        self._show_progress(False)
        if message:
            QMessageBox.warning(self, "Track skier", message)
        else:
            self.statusBar().showMessage("Tracking cancelled", 4000)

    def _load_pose(self, video: Path) -> None:
        try:
            track = load_track(video)
        except Exception as exc:  # unreadable file: the clip can simply be tracked again
            self.statusBar().showMessage(f"Could not read the tracking file: {exc}", 8000)
            track = None
        self._set_pose(track)

    def _set_pose(self, track: PoseTrack | None) -> None:
        info = self.playback.info if self.playback else None
        self.pose = process(track, info.average_fps or 25) if track is not None and info else None
        self.pose_overlay.set_pose(self.pose)
        self.track = track if self.pose is not None else None
        self._update_ski_path()
        self.follow_cam.set_pose(self.pose, info.average_fps if info else 25)
        if not self.follow_cam.available:
            self.follow_action.setChecked(False)
        self.follow_action.setEnabled(self.follow_cam.available)
        self._times = (
            np.array([info.time_of(i) for i in range(info.frame_count)]) if info else np.zeros(0)
        )
        self._update_analysis()
        if self.pose is not None and not self.angle_dock.isVisible():
            if self.fullscreen_action.isChecked():
                self._angles_after_fullscreen = True
            else:
                self._show_angles()
        self.delete_pose_action.setEnabled(self.pose is not None)
        self.skeleton_action.setEnabled(self.pose is not None)

    def _show_angles(self) -> None:
        self.angle_dock.show()
        self.resizeDocks([self.angle_dock], [max(220, self.height() // 4)], Qt.Orientation.Vertical)

    # --- technique metrics ----------------------------------------------------------------

    def _vertical_refs(self) -> list:
        drawings = self.document.data.drawings if self.document else []
        return [(d.frame, tuple(d.points)) for d in drawings if d.kind == "vertical"]

    def _on_drawings_changed(self) -> None:
        if self._vertical_refs() != self._verticals:  # other drawings don't affect metrics
            self._update_analysis()

    def _update_analysis(self) -> None:
        """Recompute metrics and turns (after tracking, markers or vertical references
        change) and show them in the Angles and Turns panels."""
        pose, doc, pb = self.pose, self.document, self.playback
        self._verticals = self._vertical_refs()
        self.feedback_panel.set_track(self.track, self._times)
        if pose is None or doc is None or pb is None:
            self.metrics, self.turn_stats = None, []
            self.angle_panel.set_data(None, [], [])
            self.turns_panel.set_stats([], None)
            return
        analysis = analyse(pose, doc.data, self._times)
        self.metrics, self.turn_stats = analysis.metrics, analysis.stats
        self.angle_panel.set_data(self._times, graph_series(pose, self.metrics), analysis.turns)
        self.angle_panel.set_markers(doc.data.markers)
        self.angle_panel.set_frame(max(pb.shown_index, 0))
        self.turns_panel.set_stats(self.turn_stats, self._times)

    def show_feedback(self) -> None:
        if self.document:
            self.feedback_dock.show()
            self.feedback_dock.raise_()
            self.resizeDocks([self.feedback_dock], [460], Qt.Orientation.Horizontal)
            self.feedback_panel.refresh()

    def _replay_feedback(self, start: int, end: int) -> None:
        if self.playback:
            pb = self.playback
            pb.pause()
            pb.loop_in = max(0, min(start, pb.last))
            pb.loop_out = max(pb.loop_in, min(end, pb.last))
            pb._update_loop()
            pb.seek(pb.loop_in)
            pb.play()

    def _csv_path(self, title: str, suffix: str) -> str | None:
        if not self.document:
            return None
        video = self.document.video_path
        default = str(video.with_name(f"{video.stem} {suffix}.csv"))
        path, _ = QFileDialog.getSaveFileName(self, title, default, "CSV (*.csv)")
        return path or None

    def export_turns(self) -> None:
        if not self.turn_stats:
            QMessageBox.information(self, "Export turns", "No turns yet: track the skier first.")
            return
        path = self._csv_path("Export turns", "turns")
        if not path:
            return
        keys = list(self.turn_stats[0].values())
        header = ["Turn", "Side", "Start (s)", "End (s)", *keys]
        rows = [
            [i + 1, s.turn.side, self._times[s.turn.start], self._times[s.turn.end],
             *(float(v) for v in s.values().values())]
            for i, s in enumerate(self.turn_stats)
        ]  # fmt: skip
        for label, side in (
            ("Average left", "left"),
            ("Average right", "right"),
            ("Average", None),
        ):
            values = averages(self.turn_stats, side)
            rows.append([label, side or "", None, None, *(values.get(k) for k in keys)])
        write_csv(path, header, rows, decimal_point=QLocale().decimalPoint())
        self.statusBar().showMessage(f"Saved {path}", 6000)

    def export_metrics(self) -> None:
        if self.metrics is None or self.pose is None:
            QMessageBox.information(self, "Export metrics", "Track the skier first.")
            return
        path = self._csv_path("Export metrics per frame", "metrics")
        if not path:
            return
        series = graph_series(self.pose, self.metrics)
        extra = {
            "Shoulder tilt": self.metrics.shoulder_tilt,
            "Stance width": self.metrics.stance_width,
        }
        header = ["Frame", "Time (s)", *(s.name for s in series), *extra]
        rows = []
        for i in range(len(self._times)):
            values = [s.values[i] for s in series] + [v[i] for v in extra.values()]
            rows.append(
                [i + 1, float(self._times[i]), *(None if np.isnan(v) else float(v) for v in values)]
            )
        write_csv(path, header, rows, decimal_point=QLocale().decimalPoint())
        self.statusBar().showMessage(f"Saved {path}", 6000)

    # --- export -------------------------------------------------------------------------

    def _renderer(self, drawings=True, skeleton=True, caption=True, ski=None) -> FrameRenderer:
        """``ski``: draw the ski path (default: as on screen)."""
        if ski is None:
            ski = self.ski_action.isChecked()
        return FrameRenderer(
            self.playback.info,
            self.document.data,
            self.pose,
            self.metrics,
            [s.turn for s in self.turn_stats],
            drawings=drawings,
            skeleton=skeleton and self.skeleton_action.isChecked(),
            caption=caption,
            ski_path=self.ski_overlay.path if ski else None,
            ski_mode=self.ski_overlay.mode,
        )

    def snapshot(self):
        """The frame on screen with its drawings, skeleton and caption, full size."""
        frame = self.view.frame_item.array
        if not (self.document and self.playback) or frame is None:
            return None
        return self._renderer().render(self.playback.shown_index, frame)

    def save_snapshot(self) -> None:
        image = self.snapshot()
        if image is None:
            return
        video = self.document.video_path
        default = video.with_name(f"{video.stem} frame {self.playback.shown_index + 1}.png")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save snapshot", str(default), "PNG image (*.png);;JPEG image (*.jpg)"
        )
        if path and image.save(path):
            self.statusBar().showMessage(f"Saved {path}", 6000)
        elif path:
            QMessageBox.warning(self, "Save snapshot", f"Could not save {path}")

    def copy_snapshot(self) -> None:
        image = self.snapshot()
        if image is not None:
            QApplication.clipboard().setImage(image)
            self.statusBar().showMessage(
                "Snapshot copied: paste it into a message or document", 5000
            )

    def export_ranges(self) -> list[tuple[str, int, int]]:
        pb, doc = self.playback, self.document
        ranges = [(f"Whole clip ({format_time(pb.info.duration, 1)})", 0, pb.last)]
        if pb.loop_in is not None and pb.loop_out is not None:
            ranges.insert(
                0,
                (
                    f"Loop region (frames {pb.loop_in + 1}-{pb.loop_out + 1})",
                    pb.loop_in,
                    pb.loop_out,
                ),
            )
        frames = sorted(m.frame for m in doc.data.markers)
        if len(frames) >= 2:
            ranges.append(
                (
                    f"First to last marker (frames {frames[0] + 1}-{frames[-1] + 1})",
                    frames[0],
                    frames[-1],
                )
            )
        return ranges

    def export_video(self) -> None:
        if not (self.document and self.playback):
            QMessageBox.information(self, "Export video", "Open a video first.")
            return
        self.playback.pause()
        video = self.document.video_path
        dialog = ExportDialog(
            self.playback.info,
            video.with_name(f"{video.stem} export.mp4"),
            self.export_ranges(),
            self.pose is not None,
            self,
            has_ski_path=self.ski_overlay.path is not None,
            ski_path_on=self.ski_action.isChecked(),
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        options = dialog.options()
        if options.path.resolve() == video.resolve():
            QMessageBox.warning(
                self, "Export video", "Choose a different file name than the video."
            )
            return
        # Drawings are temporary (for the frame on screen), so not part of a video.
        renderer = self._renderer(False, options.skeleton, options.caption, options.ski_path)
        try:
            finished = run_with_progress(self, video, renderer, options)
        except Exception as exc:
            QMessageBox.critical(self, "Export video", f"Export failed:\n{exc}")
            return
        if finished:
            self.statusBar().showMessage(f"Exported {options.path.with_suffix('.mp4')}", 8000)
        else:
            self.statusBar().showMessage("Export cancelled", 4000)

    def show_guide(self) -> None:
        """Open (or bring forward) the user guide, which can stay open alongside."""
        from skianalys.ui.help_guide import HelpGuide

        if self._guide is None:
            self._guide = HelpGuide(self)
        self._guide.show()
        self._guide.raise_()
        self._guide.activateWindow()

    def show_about(self) -> None:
        from skianalys import __version__

        QMessageBox.about(
            self,
            "About Skianalys",
            f"<h3>Skianalys {__version__}</h3>"
            "<p>Video analysis for alpine skiing: frame-accurate playback, drawing, timing, "
            "run comparison and body tracking with ski technique metrics.</p>"
            "<p><b>Built with</b>: Qt / PySide6 (LGPL), FFmpeg via PyAV, ONNX Runtime (MIT), "
            "pyqtgraph (MIT), NumPy (BSD). Body tracking uses OpenMMLab's RTMPose and YOLOX "
            "models (Apache-2.0), with pre-processing adapted from rtmlib (Apache-2.0).</p>"
            "<p>Angles are 2D estimates from video: compare runs filmed from the same spot.</p>",
        )

    # --- follow cam -----------------------------------------------------------------------

    def _set_follow(self, on: bool) -> None:
        if not on:
            self.follow_cam.stop()
            return
        frame = self.playback.shown_index if self.playback else 0
        if self.follow_cam.start(frame):
            self.statusBar().showMessage(
                "Following the skier: the wheel zooms; C, dragging or Ctrl+0 stops it", 6000
            )
            self.banner.show_message(
                "<b>Following the skier</b> · the wheel zooms · C or dragging stops it",
                2500,
                bottom=True,
            )
        else:
            self.follow_action.setChecked(False)
            self.statusBar().showMessage("Track the skier first (T)", 5000)

    def _stop_follow(self, reason: str = "") -> None:
        if self.follow_action.isChecked():
            self.follow_action.setChecked(False)
            if reason:
                self.statusBar().showMessage(f"Follow cam off: {reason}", 4000)

    def _fit_view(self) -> None:
        self._stop_follow()
        self.view.fit()

    # --- ski path ---------------------------------------------------------------------

    def _update_ski_path(self) -> None:
        """Rebuild the ski path from the tracking (if its camera motion is measured)."""
        track, pose = self.track, self.pose
        path = None
        if pose is not None and track is not None and track.camera is not None:
            fps = self.playback.info.average_fps or 25
            path = ski_path(pose, track.camera, track.camera_quality >= MIN_QUALITY, fps)
        self.ski_overlay.set_path(path, typical_height(pose) if pose is not None else None)
        self.ski_action.setEnabled(pose is not None)
        if pose is None:
            self.ski_action.setChecked(False)

    def _toggle_ski_path(self, on: bool) -> None:
        self.ski_overlay.set_visible(on)
        if not on or self.track is None or self.track.camera is not None:
            return
        # Tracked before the ski path existed: measure the camera motion once.
        if self.pose_job is not None:
            self.statusBar().showMessage("Wait for the running job to finish", 5000)
            self.ski_action.setChecked(False)
            return
        job = CameraJob(self.document.video_path, self.track, self)
        job.progress.connect(self._on_pose_progress)
        job.succeeded.connect(self._on_camera_done)
        job.failed.connect(self._on_pose_failed)
        job.finished.connect(job.deleteLater)
        self.pose_job = job
        self._show_progress(True)
        self._on_pose_progress("Measuring camera motion", 0, 0)
        job.start()

    def _on_camera_done(self, track: PoseTrack) -> None:
        video = self.pose_job.video if self.pose_job else None
        self.pose_job = None
        self._show_progress(False)
        if self.document and self.document.video_path == video:
            self.track = track
            self._update_ski_path()
            self.ski_overlay.set_frame(self.playback.shown_index)
        self.statusBar().showMessage("Camera motion measured: the ski path is ready", 6000)
        self.banner.show_message("<b>The ski path is ready</b>", 2500, bottom=True)

    def _set_ski_mode(self, mode: str) -> None:
        self.ski_overlay.set_mode(mode)
        self.settings.setValue("ski_path/mode", mode)

    def delete_tracking(self) -> None:
        if not (self.document and self.pose is not None):
            return
        answer = QMessageBox.question(self, "Delete tracking", "Delete the skeleton for this clip?")
        if answer == QMessageBox.StandardButton.Yes:
            pose_path(self.document.video_path).unlink(missing_ok=True)
            self._set_pose(None)

    def _set_dark(self, dark: bool) -> None:
        self.settings.setValue("theme", "dark" if dark else "light")
        apply_theme(dark)
        refresh_icons(self)
        self.welcome.set_recent(self.recent_files())
        self.timing_panel.refresh_markers()
        self.clip_label.setStyleSheet(f"color: {muted().name()};")
        if self.playback and self.playback.shown_index >= 0:  # recolours the position text
            self._on_frame_shown(self.playback.shown_index, self.view.frame_item.array)

    def closeEvent(self, event) -> None:
        if not self.feedback_panel.shutdown():
            event.ignore()
            return
        if not self.garmin_panel.shutdown():
            event.ignore()
            return
        if self.pose_job:
            self.pose_job.cancel()
            self.pose_job.wait(5000)
        self.fullscreen_action.setChecked(False)  # the next start shouldn't be fullscreen
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("window_state", self._layout or self.saveState(LAYOUT_VERSION))
        if self.compare_view is not None:
            self.compare_view.shutdown()
        self._close_document()
        if self.playback:
            self.playback.close()
        super().closeEvent(event)
