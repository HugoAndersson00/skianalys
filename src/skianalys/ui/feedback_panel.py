"""Dockable feedback controller: setup, the measured review, AI coaching and its report."""

from __future__ import annotations

from contextlib import suppress

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.feedback import credentials
from skianalys.core.feedback.analysis import fingerprint, make_report, request_estimate
from skianalys.core.feedback.knowledge import sources
from skianalys.core.feedback.models import (
    DEFAULT_MODEL,
    MODELS,
    FeedbackContext,
    SavedFeedback,
)
from skianalys.core.feedback.storage import load_feedback, save_feedback
from skianalys.ui.feedback_job import FeedbackJob
from skianalys.ui.feedback_view import details_html, overview_html, research_html

OLD_DEFAULT_MODEL = "gpt-6-astra"
# Per-turn table: (feature, column title with unit, decimals)
TURN_COLUMNS = (
    ("peak_inclination", "Inclination (°)", 0),
    ("angulation_apex", "Angulation (°)", 0),
    ("apex_timing", "Apex (% of turn)", 0),
    ("inside_hand_height", "Inside hand (torso)", 2),
    ("leg_length_ratio", "Leg ratio", 2),
)


class AISettings(QDialog):
    def __init__(self, key, model, remembered, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OpenAI feedback settings")
        self.resize(480, 300)
        layout = QVBoxLayout(self)
        info = QLabel(
            "Use your own OpenAI API key. API usage is billed by OpenAI separately. "
            "The key stays on this computer and is never included in saved reports."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        form = QFormLayout()
        self.key = QLineEdit(key)
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("Paste your API key")
        # The latest models to pick from; another model id can be typed in.
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(list(MODELS))
        self.model.setCurrentText(model)
        self.price = QLabel()
        self.price.setWordWrap(True)
        self.model.currentTextChanged.connect(self._show_price)
        self._show_price(model)
        form.addRow("API key", self.key)
        form.addRow("Vision model", self.model)
        form.addRow("", self.price)
        layout.addLayout(form)
        self.remember = QCheckBox("Remember key in Windows Credential Manager")
        self.remember.setChecked(remembered)
        layout.addWidget(self.remember)
        note = QLabel(
            "Key frames of the skier, the measurements and course context are sent only "
            "when you click Get AI coaching. Audio, athlete names, filenames and Garmin data "
            "are excluded. OpenAI may retain abuse-monitoring data even with response "
            "storage disabled."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _show_price(self, model):
        if model.strip() in MODELS:
            input_price, output_price, note = MODELS[model.strip()]
            self.price.setText(
                f"{note.capitalize()}: USD {input_price:g} per million input tokens, "
                f"{output_price:g} per million output tokens."
            )
        else:
            self.price.setText("Another model: its cost isn't estimated; check its API pricing.")


class FeedbackPanel(QWidget):
    seek_requested = Signal(int)
    loop_requested = Signal(int, int)
    track_requested = Signal()
    message = Signal(str)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        if self.settings.value("feedback/model") == OLD_DEFAULT_MODEL and not self.settings.value(
            "feedback/model_migrated"
        ):
            self.settings.setValue("feedback/model", DEFAULT_MODEL)  # the default changed
        self.settings.setValue("feedback/model_migrated", True)
        self.document = self.track = self.preview = self.report = None
        self._biomech = None  # the measurements behind ``preview``
        self.job = None
        self._generation = 0
        self._loading = False
        self._save_blocked = False
        self._api_key = ""
        self._remembered = False
        self._key_checked = False
        self._times = np.zeros(0)
        self._loop_range = None
        self._saved_range = None
        self._show_local = False
        self._analysis_error = self._error_fingerprint = ""
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(180)
        self._refresh_timer.timeout.connect(self.refresh)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        form = QFormLayout()
        self.discipline = QComboBox()
        self.discipline.addItem("Choose GS or SL", "")
        self.discipline.addItem("Giant slalom (GS)", "GS")
        self.discipline.addItem("Slalom (SL)", "SL")
        self.view = QComboBox()
        self.view.addItem("Auto (detected per turn)", "auto")
        self.view.addItem("Front or rear", "frontal")
        self.view.addItem("Side", "side")
        self.range_box = QComboBox()
        self.range_box.addItem("Whole video", "whole")
        self.range_box.addItem("Current loop", "loop")
        self.course = QLineEdit()
        self.course.setMaxLength(500)
        self.course.setPlaceholderText("Optional: pitch, snow, gate pattern (e.g. steep, hairpins)")
        form.addRow("Discipline", self.discipline)
        form.addRow("Camera view", self.view)
        layout.addLayout(form)
        self.options_dialog = QDialog(self)
        self.options_dialog.setWindowTitle("Analysis options")
        self.options_dialog.resize(460, 180)
        options_layout = QVBoxLayout(self.options_dialog)
        options_form = QFormLayout()
        options_form.addRow("Range", self.range_box)
        options_form.addRow("Course context", self.course)
        options_layout.addLayout(options_form)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.options_dialog.hide)
        options_layout.addWidget(close)
        row = QHBoxLayout()
        self.track_button = QPushButton("Track skier...")
        self.local_button = QPushButton("Measured review")
        self.analyse_button = QPushButton("Get AI coaching")
        self.cancel_button = QPushButton("Stop")
        self.more_button = QPushButton("More")
        menu = QMenu(self.more_button)
        self.options_action = menu.addAction("Analysis options...", self.options_dialog.show)
        self.settings_button = menu.addAction("AI settings...", self.configure_ai)
        self.copy_button = menu.addAction(
            "Copy report", lambda: QApplication.clipboard().setText(self.overview.toPlainText())
        )
        menu.addAction("Show AI coaching", self.show_ai_report)
        menu.addAction("Biomechanics and research...", self.show_research)
        menu.addAction("Track skier again...", self.track_requested.emit)
        self.more_button.setMenu(menu)
        for button in (
            self.track_button,
            self.local_button,
            self.analyse_button,
            self.cancel_button,
            self.more_button,
        ):
            row.addWidget(button)
        layout.addLayout(row)
        self.track_button.clicked.connect(self.track_requested.emit)
        self.local_button.clicked.connect(self.show_local)
        self.analyse_button.clicked.connect(self.start_analysis)
        self.cancel_button.clicked.connect(self.cancel)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        layout.addWidget(self.estimate)
        self.disclosure = QLabel("AI coaching sends key frames to OpenAI. API charges apply.")
        self.disclosure.setWordWrap(True)
        self.status = QLabel("Open a video to get started.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # busy: a single request
        self.progress.hide()
        layout.addWidget(self.progress)
        self.tabs = QTabWidget()
        self.overview = self._browser()
        self.tabs.addTab(self.overview, "Report")
        turns_page = QWidget()
        turns_layout = QVBoxLayout(turns_page)
        turns_layout.setContentsMargins(0, 0, 0, 0)
        hint = QLabel(
            "Double-click a turn to seek. Turns run edge change to edge change: mark edge "
            "changes with E to correct them. Left/right is the lean as seen on screen."
        )
        hint.setWordWrap(True)
        turns_layout.addWidget(hint)
        headers = ["Turn", "Time (s)", "Lean", "View"] + [c[1] for c in TURN_COLUMNS]
        self.turns = QTableWidget(0, len(headers))
        self.turns.setHorizontalHeaderLabels(headers)
        self.turns.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.turns.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.turns.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.turns.verticalHeader().hide()
        self.turns.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.turns.horizontalHeader().setStretchLastSection(True)
        turns_layout.addWidget(self.turns)
        self.turns.cellDoubleClicked.connect(self._seek_row)
        turn_buttons = QHBoxLayout()
        self.replay_button = QPushButton("Replay selected turn")
        self.evidence_button = QPushButton("All measurements")
        self.replay_button.clicked.connect(self._replay_row)
        self.evidence_button.clicked.connect(lambda: self.tabs.setCurrentIndex(2))
        turn_buttons.addWidget(self.replay_button)
        turn_buttons.addWidget(self.evidence_button)
        turns_layout.addLayout(turn_buttons)
        self.tabs.addTab(turns_page, "Turns")
        self.evidence = self._browser()
        self.tabs.addTab(self.evidence, "Details")
        self.research = self._browser()
        self.research.setHtml(research_html())
        self.research_dialog = QDialog(self)
        self.research_dialog.setWindowTitle("Biomechanics and research")
        self.research_dialog.resize(640, 650)
        QVBoxLayout(self.research_dialog).addWidget(self.research)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.disclosure)
        for combo in (self.discipline, self.view, self.range_box):
            combo.currentIndexChanged.connect(self.invalidate)
        self.course.textEdited.connect(self.invalidate)
        self._render()
        self._controls()

    def show_research(self):
        self.research_dialog.show()

    def show_ai_report(self):
        self._show_local = False
        self.tabs.setCurrentIndex(0)
        self._render()

    @property
    def model(self):
        return str(self.settings.value("feedback/model", DEFAULT_MODEL))

    def _browser(self):
        browser = QTextBrowser()
        browser.setOpenLinks(False)
        browser.anchorClicked.connect(self._link)
        return browser

    def _link(self, url):
        if url.scheme() == "action":
            actions = {
                "ai": self.start_analysis,
                "measured": self.show_local,
                "options": self.options_dialog.show,
                "track": self.track_requested.emit,
            }
            if not self.job and url.path() in actions:
                actions[url.path()]()
        elif url.scheme() == "seek":
            with suppress(ValueError):
                self.seek_requested.emit(int(url.path()))
        elif url.scheme() == "loop":
            try:
                start, end = map(int, url.path().split(":"))
                self.loop_requested.emit(start, end)
            except ValueError:
                pass
        elif url.toString() in {s["url"] for s in sources().values()}:
            QDesktopServices.openUrl(url)

    def context(self):
        if not self.document or not self.discipline.currentData():
            return None
        start, end = 0, self.document.info.frame_count - 1
        if self.range_box.currentData() == "loop":
            if self._loop_range is None:
                return None
            start, end = self._loop_range
        elif self.range_box.currentData() == "saved" and self._saved_range:
            start, end = self._saved_range
        if end <= start:
            return None
        return FeedbackContext(
            discipline=self.discipline.currentData(),
            start_frame=start,
            end_frame=end,
            view=self.view.currentData(),
            course_context=self.course.text().strip(),
        )

    def set_document(self, document):
        self._generation += 1
        self.cancel()
        self._refresh_timer.stop()
        self.document = document
        self.track = self.preview = self.report = self._biomech = None
        self._times = np.zeros(0)
        self._loop_range = None
        self._save_blocked = False
        self._loading = True
        self._saved_range = None
        self._show_local = False
        self._analysis_error = self._error_fingerprint = ""
        self.range_box.setCurrentIndex(0)
        if self.range_box.count() > 2:
            self.range_box.removeItem(2)
        self.view.setCurrentIndex(0)
        self.course.clear()
        discipline = document.data.run.discipline if document else ""
        self.discipline.setCurrentIndex(max(0, self.discipline.findData(discipline)))
        if document:
            try:
                saved = load_feedback(document.video_path)
                if saved:
                    self.report = saved.report
                    self._analysis_error, self._error_fingerprint = (
                        saved.analysis_error,
                        saved.error_fingerprint,
                    )
                    self.discipline.setCurrentIndex(
                        self.discipline.findData(saved.context.discipline)
                    )
                    self.view.setCurrentIndex(max(0, self.view.findData(saved.context.view)))
                    self.course.setText(saved.context.course_context)
                    # A saved analysis range does not alter the player's loop.
                    if (
                        saved.context.start_frame != 0
                        or saved.context.end_frame != document.info.frame_count - 1
                    ) and saved.context.end_frame < document.info.frame_count:
                        self._saved_range = (saved.context.start_frame, saved.context.end_frame)
                        self.range_box.addItem("Saved selection", "saved")
                        self.range_box.setCurrentIndex(2)
            except (ValueError, OSError):
                self._save_blocked = True
                self.message.emit(
                    "Saved feedback could not be read and was left untouched. "
                    "Rename its .skianalys.feedback.json file to save a new report."
                )
        self._loading = False
        self.status.setText(
            "Track the skier to measure the turns." if document else "Open a video."
        )
        self._render()
        self._controls()

    def set_track(self, track, times):
        self.track, self._times = track, times
        self.invalidate()

    def set_loop_range(self, value):
        if value != self._loop_range:
            self._loop_range = value
            if self.range_box.currentData() == "loop":
                self.invalidate()

    def invalidate(self, *_args):
        if self._loading:
            return
        self._generation += 1
        self.cancel()
        self.preview = self._biomech = None
        self._controls()
        self._render()
        self._refresh_timer.start()

    def refresh(self):
        self._refresh_timer.stop()
        context = self.context()
        if context is None:
            self.preview = self._biomech = None
            self.status.setText("Confirm GS or SL and choose a valid video range.")
        elif self.track is None:
            self.preview = self._biomech = None
            self.status.setText("Track the skier first. The measured review works offline.")
        else:
            try:
                self.preview, self._biomech = make_report(
                    self.document.video_path,
                    self.track,
                    self.document.data,
                    self._times,
                    context,
                    self.model,
                )
                count = len(self.preview.turns)
                self.status.setText(
                    f"Measured review ready: {count} turns."
                    if count
                    else "No complete turns found. Mark edge changes (E) or choose another range."
                )
                if self.report is None or self.report.status == "local":
                    self.report = self.preview
            except (ValueError, IndexError, OSError):
                self.preview = self._biomech = None
                self.status.setText(
                    "Tracking or timestamps do not match this video. Track it again."
                )
        self._persist()
        self._render()
        self._controls()

    def show_local(self):
        self.refresh()
        self._show_local = True
        self.tabs.setCurrentIndex(0)
        self._render()

    def _persist(self):
        context = self.context()
        if self.document and context and not self._save_blocked:
            try:
                save_feedback(
                    self.document.video_path,
                    SavedFeedback(
                        context=context,
                        report=self.report or self.preview,
                        analysis_error=self._analysis_error,
                        error_fingerprint=self._error_fingerprint,
                    ),
                )
            except OSError:
                self.status.setText(
                    "Feedback is available here, but could not be saved beside the video."
                )

    def configure_ai(self):
        if not self._key_checked:
            self._key_checked = True
            try:
                self._api_key = credentials.load_key()
                self._remembered = bool(self._api_key)
            except Exception:
                self.message.emit(
                    "Windows Credential Manager is unavailable; use a session-only key."
                )
        dialog = AISettings(self._api_key, self.model, self._remembered, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._api_key = dialog.key.text().strip()
        old_model = self.model
        chosen = dialog.model.currentText().strip()
        self.settings.setValue("feedback/model", chosen or DEFAULT_MODEL)
        try:
            if dialog.remember.isChecked() or self._remembered:
                credentials.save_key(self._api_key if dialog.remember.isChecked() else "")
            self._remembered = dialog.remember.isChecked() and bool(self._api_key)
        except Exception:
            self.message.emit("The key is usable for this session, but credential storage failed.")
        if old_model != self.model:
            self.invalidate()
        self._controls()

    def start_analysis(self):
        if self.job is not None:
            return
        self.refresh()
        if self.preview is None or request_estimate(self.preview, self.model)[1] == 0:
            return
        if not self._api_key:
            self.configure_ai()
        if not self._api_key:
            self.status.setText("Add an OpenAI API key in AI settings to get AI coaching.")
            return
        # Configuration may change the model/fingerprint; refresh before snapshotting.
        self.refresh()
        if self.preview is None or self._biomech is None:
            return
        self._show_local = False
        self._analysis_error = self._error_fingerprint = ""
        self.tabs.setCurrentIndex(0)
        self._generation += 1
        token = self._generation
        job = FeedbackJob(
            self.document.video_path,
            self.track,
            self._biomech,
            self.preview,
            self._api_key,
            self.model,
            self,
        )
        self.job = job
        job.progress.connect(lambda text: self._progress(token, text))
        job.succeeded.connect(lambda report: self._succeeded(token, report))
        job.failed.connect(lambda message: self._failed(token, message))
        job.finished.connect(lambda: self._finished(job))
        self.progress.show()
        self.status.setText("Preparing key frames…")
        self._controls()
        self._render()
        job.start()

    def _current(self, token):
        if token != self._generation or self.document is None or self.preview is None:
            return False
        context = self.context()
        if context is None:
            return False
        try:
            return self.preview.fingerprint == fingerprint(
                self.document.video_path,
                self.track,
                self.document.data,
                self._times,
                context,
                self.model,
            )
        except OSError:
            return False

    def _progress(self, token, text):
        if self._current(token):
            self.status.setText(text + "…")

    def _succeeded(self, token, report):
        if self._current(token):
            self.report = report
            self._analysis_error = self._error_fingerprint = ""
            self.status.setText("AI coaching ready. Check its findings against the video.")
            self._persist()
            self._render()

    def _failed(self, token, message):
        if token == self._generation:
            self._analysis_error = message or "Analysis stopped. The measured review is kept."
            self._error_fingerprint = self.preview.fingerprint if self.preview else ""
            self.status.setText(message or "AI coaching cancelled. The measured review is kept.")
            self._persist()
            self._render()

    def _finished(self, job):
        if self.job is job:
            self.job = None
            self.progress.hide()
            self._controls()
            self._render()
        job.deleteLater()

    def cancel(self):
        if self.job is not None:
            self.job.cancel()

    def shutdown(self):
        self._refresh_timer.stop()
        self._generation += 1
        if self.job is not None and self.job.isRunning():
            self.job.cancel()
            if not self.job.wait(5000):
                self.status.setText("Finishing analysis cancellation; close again shortly.")
                return False
        self._persist()
        return True

    def _displayed(self):
        if self._show_local and self.preview is not None:
            return self.preview
        return self.report or self.preview

    def _render(self):
        report = self._displayed()
        outdated = report is not None and (
            self.preview is None or report.fingerprint != self.preview.fingerprint
        )
        error = (
            self._analysis_error
            if self.preview and self._error_fingerprint == self.preview.fingerprint
            else ""
        )
        self.overview.setHtml(
            overview_html(report, outdated, error, self.job is not None, self._show_local)
        )
        self.turns.setRowCount(len(report.turns) if report else 0)
        for row, turn in enumerate(report.turns if report else []):
            cells = [
                str(turn.number),
                f"{turn.start_time:.2f}–{turn.end_time:.2f}",
                turn.side,
                turn.view + ("" if turn.view_confident else "?"),
            ]
            for feature, _title, decimals in TURN_COLUMNS:
                value = turn.values.get(feature)
                cells.append(f"{value:.{decimals}f}" if value is not None else "–")
            for col, value in enumerate(cells):
                self.turns.setItem(row, col, QTableWidgetItem(value))
        self.evidence.setHtml(details_html(report))

    def _controls(self):
        busy = self.job is not None
        valid = self.context() is not None
        self.track_button.setEnabled(self.document is not None and not busy)
        self.local_button.setEnabled(valid and not busy)
        for widget in (self.discipline, self.view, self.range_box, self.course):
            widget.setEnabled(self.document is not None and not busy)
        self.settings_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.cancel_button.setVisible(busy)
        self.track_button.setVisible(self.track is None)
        self.options_action.setEnabled(not busy)
        self.copy_button.setEnabled(self._displayed() is not None)
        images, requests, cost = (
            request_estimate(self.preview, self.model) if self.preview else (0, 0, "")
        )
        self.analyse_button.setEnabled(valid and not busy and requests > 0)
        short_cost = cost.split(" (")[0] if cost.startswith("about USD") else "check API pricing"
        self.estimate.setText(
            f"{self.model} | {short_cost}" if requests else "The measured review works offline."
        )
        self.estimate.setToolTip(
            f"{images} original images | {requests} request | {cost}. "
            "Estimated pricing checked 26 Oct 2026; actual billing may differ."
        )
        self.replay_button.setEnabled(self._displayed() is not None)
        self.evidence_button.setEnabled(self._displayed() is not None)

    def _selected(self, row=None):
        report = self._displayed()
        row = self.turns.currentRow() if row is None else row
        return report.turns[row] if report and 0 <= row < len(report.turns) else None

    def _seek_row(self, row, _col):
        turn = self._selected(row)
        if turn:
            self.seek_requested.emit(turn.start_frame)

    def _replay_row(self):
        turn = self._selected()
        if turn:
            self.loop_requested.emit(turn.start_frame, turn.end_frame)
