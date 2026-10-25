from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.video import VideoDecoder
from skianalys.ui.player_widget import PlayerView

VIDEO_FILTER = "Video (*.mp4 *.mov *.m4v *.avi *.mkv *.mts);;All files (*)"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Skianalys")
        self.resize(1280, 800)
        self.setAcceptDrops(True)

        self.decoder: VideoDecoder | None = None
        self.index = 0
        # Playback anchor: wall-clock start and the clip time it corresponds to.
        self._play_wall = 0.0
        self._play_clip_time = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(5)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)

        self.view = PlayerView()
        self.play_button = QPushButton("Play")
        self.play_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.play_button.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider)
        self.position_label = QLabel("-")
        self.position_label.setMinimumWidth(220)

        transport = QHBoxLayout()
        transport.addWidget(self.play_button)
        transport.addWidget(self.slider, 1)
        transport.addWidget(self.position_label)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(self.view, 1)
        layout.addLayout(transport)
        self.setCentralWidget(central)

        self._create_actions()
        self.statusBar().showMessage("Open a video with Ctrl+O or drop a file here")

    def _create_actions(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._add_action(
            file_menu, "&Open video...", QKeySequence.StandardKey.Open, self.open_dialog
        )
        file_menu.addSeparator()
        self._add_action(file_menu, "&Quit", QKeySequence.StandardKey.Quit, self.close)

        play_menu = self.menuBar().addMenu("&Playback")
        for text, key, slot in [
            ("Play / pause", "Space", self.toggle_play),
            ("Next frame", "Right", lambda: self.step(1)),
            ("Previous frame", "Left", lambda: self.step(-1)),
            ("Forward 10 frames", "Shift+Right", lambda: self.step(10)),
            ("Back 10 frames", "Shift+Left", lambda: self.step(-10)),
            ("First frame", "Home", lambda: self.seek(0)),
            ("Last frame", "End", lambda: self.seek(len(self.decoder) - 1 if self.decoder else 0)),
        ]:
            self._add_action(play_menu, text, QKeySequence(key), slot)

    def _add_action(self, menu, text, shortcut, slot) -> QAction:
        action = QAction(text, self)
        action.setShortcut(shortcut)
        action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # --- opening -------------------------------------------------------------------------

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", VIDEO_FILTER)
        if path:
            self.open_video(path)

    def open_video(self, path: str | Path) -> None:
        self.pause()
        try:
            decoder = VideoDecoder(path)
        except Exception as exc:  # show any probe/decode failure to the user
            QMessageBox.critical(self, "Could not open video", f"{path}\n\n{exc}")
            return
        if self.decoder:
            self.decoder.close()
        self.decoder = decoder
        info = decoder.info
        self.setWindowTitle(f"Skianalys - {info.path.name}")
        self.slider.blockSignals(True)
        self.slider.setRange(0, info.frame_count - 1)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        vfr = " | variable frame rate" if info.is_vfr else ""
        self.statusBar().showMessage(
            f"{info.width}x{info.height} | {info.average_fps:.2f} fps avg | "
            f"{info.frame_count} frames | {info.duration:.2f} s{vfr}"
        )
        self.seek(0)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self.open_video(urls[0].toLocalFile())

    # --- navigation ----------------------------------------------------------------------

    def seek(self, index: int) -> None:
        if not self.decoder:
            return
        index = min(max(index, 0), len(self.decoder) - 1)
        self.index = index
        self.view.show_image(self.decoder.frame(index))
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        info = self.decoder.info
        self.position_label.setText(
            f"frame {index + 1} / {info.frame_count}   {info.time_of(index):7.3f} s"
        )

    def step(self, delta: int) -> None:
        self.pause()
        self.seek(self.index + delta)

    def _on_slider(self, value: int) -> None:
        self.pause()
        self.seek(value)

    # --- playback ------------------------------------------------------------------------

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if not self.decoder:
            return
        if self.index >= len(self.decoder) - 1:
            self.seek(0)
        self._play_wall = time.perf_counter()
        self._play_clip_time = self.decoder.info.time_of(self.index)
        self._timer.start()
        self.play_button.setText("Pause")

    def pause(self) -> None:
        self._timer.stop()
        self.play_button.setText("Play")

    def _tick(self) -> None:
        assert self.decoder
        clip_time = self._play_clip_time + (time.perf_counter() - self._play_wall)
        target = self.decoder.info.index_at(clip_time)
        if target > self.index:
            # Jump straight to the target if decoding fell behind wall-clock time.
            self.seek(target)
        if self.index >= len(self.decoder) - 1:
            self.pause()

    def closeEvent(self, event) -> None:
        self.pause()
        if self.decoder:
            self.decoder.close()
        super().closeEvent(event)
