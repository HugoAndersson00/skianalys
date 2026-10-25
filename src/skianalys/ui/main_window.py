from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence, QUndoGroup
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from skianalys.ui.annotations import TOOL_HINTS, AnnotationLayer
from skianalys.ui.annotations.toolbar import COLORS, DrawingToolBar, swatch
from skianalys.ui.playback import SPEEDS, Playback
from skianalys.ui.player_widget import PlayerView
from skianalys.ui.timeline import Timeline, format_time

VIDEO_FILTER = "Video (*.mp4 *.mov *.m4v *.avi *.mkv *.mts);;All files (*)"
MAX_RECENT = 10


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
        self.layer: AnnotationLayer | None = None
        self.undo_group = QUndoGroup(self)

        self.view = PlayerView()
        self.drawing_toolbar = DrawingToolBar(self)
        self.addToolBar(self.drawing_toolbar)
        self.play_button = self._button("Play", self._toggle_play)
        self.speed_box = QComboBox()
        self.speed_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for speed in SPEEDS:
            self.speed_box.addItem(_speed_label(speed), speed)
        self.speed_box.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_box.currentIndexChanged.connect(self._on_speed_box)
        self.speed_box.setToolTip("Playback speed (Up / Down)")
        self.loop_button = self._button("Loop", self._with_playback(Playback.toggle_loop))
        self.loop_button.setCheckable(True)
        self.loop_button.setToolTip("Set loop with I (in) and O (out); P toggles, X clears")
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._on_scrub)
        self.position_label = QLabel("-")
        self.position_label.setMinimumWidth(190)

        transport = QHBoxLayout()
        transport.setContentsMargins(6, 0, 6, 0)
        transport.addWidget(self.play_button)
        transport.addWidget(self.speed_box)
        transport.addWidget(self.loop_button)
        transport.addWidget(self.timeline, 1)
        transport.addWidget(self.position_label)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(self.view, 1)
        layout.addLayout(transport)
        self.setCentralWidget(central)

        self._create_menus()
        self._update_controls()
        geometry = self.settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        self.statusBar().showMessage("Open a video with Ctrl+O or drop a file here")

    def _button(self, text: str, slot: Callable[[], None]) -> QPushButton:
        button = QPushButton(text)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(slot)
        return button

    def _with_playback(self, method: Callable[..., None], *args) -> Callable[[], None]:
        """Slot that calls ``method(playback, *args)`` if a clip is open."""

        def slot() -> None:
            if self.playback:
                method(self.playback, *args)

        return slot

    # --- menus ---------------------------------------------------------------------------

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._add_action(
            file_menu, "&Open video...", QKeySequence.StandardKey.Open, self.open_dialog
        )
        self.recent_menu = file_menu.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        file_menu.addSeparator()
        self._add_action(file_menu, "&Quit", QKeySequence.StandardKey.Quit, self.close)

        edit_menu = self.menuBar().addMenu("&Edit")
        undo = self.undo_group.createUndoAction(self, "&Undo")
        undo.setShortcut(QKeySequence.StandardKey.Undo)
        redo = self.undo_group.createRedoAction(self, "&Redo")
        redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        edit_menu.addActions([undo, redo])
        edit_menu.addSeparator()
        delete = self._add_action(
            edit_menu, "&Delete drawing", QKeySequence.StandardKey.Delete, self._delete_drawing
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

        view_menu = self.menuBar().addMenu("&View")
        self._add_action(view_menu, "Fit to window", QKeySequence("F"), self.view.fit)
        self._add_action(
            view_menu, "Zoom in", QKeySequence.StandardKey.ZoomIn, lambda: self.view.zoom_by(1.5)
        )
        self._add_action(
            view_menu,
            "Zoom out",
            QKeySequence.StandardKey.ZoomOut,
            lambda: self.view.zoom_by(1 / 1.5),
        )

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
        if self.playback:
            self.playback.close()
            self.playback.deleteLater()
        self.playback = playback
        playback.frame_shown.connect(self._on_frame_shown)
        playback.position_changed.connect(self.timeline.set_position)
        playback.state_changed.connect(self._update_controls)
        self._open_layer(path)

        info = playback.info
        self.setWindowTitle(f"Skianalys - {info.path.name}")
        self.timeline.set_clip(info)
        playback.set_speed(self.speed_box.currentData())
        self._remember(path)
        vfr = " | variable frame rate" if info.is_vfr else ""
        self.statusBar().showMessage(
            f"{info.width}x{info.height} | {info.average_fps:.2f} fps avg | "
            f"{info.frame_count} frames | {info.duration:.2f} s{vfr}"
        )
        self._update_controls()

    def _open_layer(self, path: Path) -> None:
        self._close_layer()
        layer = AnnotationLayer(self.view, path, self)
        self.layer = layer
        self.view.input_handler = layer
        self.undo_group.addStack(layer.undo_stack)
        self.undo_group.setActiveStack(layer.undo_stack)
        layer.context_menu_requested.connect(self._drawing_menu)
        layer.save_failed.connect(lambda msg: self.statusBar().showMessage(msg, 10000))
        layer.tool_changed.connect(lambda tool: self.statusBar().showMessage(TOOL_HINTS[tool]))
        self.drawing_toolbar.set_layer(layer)
        if layer.load_error:
            QMessageBox.warning(self, "Saved drawings", layer.load_error)

    def _close_layer(self) -> None:
        if self.layer:
            self.layer.close()
            self.undo_group.removeStack(self.layer.undo_stack)
            self.layer.deleteLater()
        self.layer = None
        self.view.input_handler = None
        self.drawing_toolbar.set_layer(None)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self.open_video(urls[0].toLocalFile())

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
        self.view.show_image(image)
        info = self.playback.info
        self.position_label.setText(
            f"{format_time(info.time_of(index), 2)}   frame {index + 1} / {info.frame_count}"
        )

    def _update_controls(self) -> None:
        pb = self.playback
        for widget in (self.play_button, self.speed_box, self.loop_button, self.timeline):
            widget.setEnabled(pb is not None)
        if pb is None:
            return
        if pb.playing:
            self.play_button.setText("Pause" if pb.direction > 0 else "Pause ◀")
        else:
            self.play_button.setText("Play")
        self.speed_box.blockSignals(True)
        self.speed_box.setCurrentIndex(SPEEDS.index(pb.speed))
        self.speed_box.blockSignals(False)
        has_loop = pb.loop_in is not None and pb.loop_out is not None
        self.loop_button.setEnabled(has_loop)
        self.loop_button.setChecked(pb.loop_enabled)
        self.timeline.set_loop(pb.loop_in, pb.loop_out, pb.loop_enabled)

    # --- drawings -----------------------------------------------------------------------

    def _delete_drawing(self) -> None:
        if self.layer:
            self.layer.delete_selected()

    def _escape(self) -> None:
        if self.layer:
            self.layer.escape()

    def _drawing_menu(self, drawing_id: str, global_pos: QPoint) -> None:
        layer, pb = self.layer, self.playback
        drawing = layer.annotations.get(drawing_id) if layer else None
        if drawing is None or pb is None:
            return
        menu = QMenu(self)
        show = menu.addMenu("Show")
        here = layer.frame
        options = [
            (f"Only on its frame ({drawing.frame + 1})", drawing.frame, drawing.frame),
            ("Whole clip", None, None),
            (f"From this frame ({here + 1}) on", here, None),
            (f"Up to this frame ({here + 1})", None, here),
        ]
        if pb.loop_in is not None and pb.loop_out is not None:
            options.append(
                (f"Loop region ({pb.loop_in + 1}-{pb.loop_out + 1})", pb.loop_in, pb.loop_out)
            )
        for text, start, end in options:
            action = show.addAction(text)
            action.setCheckable(True)
            action.setChecked((drawing.start, drawing.end) == (start, end))
            action.triggered.connect(lambda _=False, s=start, e=end: layer.set_visible_range(s, e))
        color_menu = menu.addMenu("Colour")
        for name, color in COLORS:
            action = color_menu.addAction(swatch(color), name)
            action.triggered.connect(lambda _=False, c=color: layer.set_style(color=c))
        if drawing.kind == "text":
            menu.addAction("Edit text...", lambda: layer.edit_text(drawing))
        menu.addSeparator()
        menu.addAction("Delete", layer.delete_selected)
        menu.exec(global_pos)

    def closeEvent(self, event) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self._close_layer()
        if self.playback:
            self.playback.close()
        super().closeEvent(event)
