"""Dockable feedback controller, guided setup and persistent report presentation."""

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
from skianalys.core.feedback.models import DEFAULT_MODEL, FeedbackContext, SavedFeedback
from skianalys.core.feedback.storage import load_feedback, save_feedback
from skianalys.ui.feedback_job import FeedbackJob
from skianalys.ui.feedback_view import evidence_html, finding_html, overview_html, research_html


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
        self.model = QLineEdit(model)
        form.addRow("API key", self.key)
        form.addRow("Vision model", self.model)
        layout.addLayout(form)
        self.remember = QCheckBox("Remember key in Windows Credential Manager")
        self.remember.setChecked(remembered)
        layout.addWidget(self.remember)
        note = QLabel(
            "Selected original images and course context are sent only when you click "
            "Get AI feedback. Audio, athlete names, filenames and Garmin data are excluded. "
            "OpenAI may retain abuse-monitoring data even with response storage disabled."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class FeedbackPanel(QWidget):
    seek_requested = Signal(int)
    loop_requested = Signal(int, int)
    track_requested = Signal()
    message = Signal(str)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.document = self.track = self.preview = self.report = self.partial = None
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
        self.view.addItem("Mixed / changing / uncertain", "mixed")
        self.view.addItem("Front or rear", "front_rear")
        self.view.addItem("Side", "side")
        self.range_box = QComboBox()
        self.range_box.addItem("Whole video", "whole")
        self.range_box.addItem("Current loop", "loop")
        self.course = QLineEdit()
        self.course.setMaxLength(500)
        self.course.setPlaceholderText("Optional: slope, snow, gate pattern; leave unknowns blank")
        self.comparable = QCheckBox("I confirm comparable turns for asymmetry feedback")
        form.addRow("Discipline", self.discipline)
        form.addRow("Camera view", self.view)
        layout.addLayout(form)
        self.options_dialog = QDialog(self)
        self.options_dialog.setWindowTitle("Analysis options")
        self.options_dialog.resize(460, 220)
        options_layout = QVBoxLayout(self.options_dialog)
        options_form = QFormLayout()
        options_form.addRow("Range", self.range_box)
        options_form.addRow("Course context", self.course)
        options_layout.addLayout(options_form)
        options_layout.addWidget(self.comparable)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.options_dialog.hide)
        options_layout.addWidget(close)
        row = QHBoxLayout()
        self.track_button = QPushButton("Track skier...")
        self.local_button = QPushButton("Quick review")
        self.analyse_button = QPushButton("Get AI feedback")
        self.cancel_button = QPushButton("Stop")
        self.more_button = QPushButton("More")
        menu = QMenu(self.more_button)
        self.options_action = menu.addAction("Analysis options...", self.options_dialog.show)
        self.settings_button = menu.addAction("AI settings...", self.configure_ai)
        self.copy_button = menu.addAction(
            "Copy report", lambda: QApplication.clipboard().setText(self.overview.toPlainText())
        )
        menu.addAction("Show AI results", self.show_ai_report)
        menu.addAction("Research and sources...", self.show_research)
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
        self.disclosure = QLabel("AI sends selected frames to OpenAI. API charges apply.")
        self.disclosure.setWordWrap(True)
        self.status = QLabel("Open a video to get started.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.tabs = QTabWidget()
        self.overview = self._browser()
        self.tabs.addTab(self.overview, "Report")
        turns_page = QWidget()
        turns_layout = QVBoxLayout(turns_page)
        turns_layout.setContentsMargins(0, 0, 0, 0)
        hint = QLabel(
            "Double-click a row to seek. E marks an edge change in the video; "
            "use markers to correct turn boundaries. Gates are optional (G)."
        )
        hint.setWordWrap(True)
        turns_layout.addWidget(hint)
        self.turns = QTableWidget(0, 4)
        self.turns.setHorizontalHeaderLabels(["Sequence", "Time (s)", "Boundaries", "Evidence"])
        self.turns.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.turns.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.turns.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.turns.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.turns.horizontalHeader().setStretchLastSection(True)
        turns_layout.addWidget(self.turns)
        self.turns.cellDoubleClicked.connect(self._seek_row)
        self.turns.itemSelectionChanged.connect(self._select_evidence)
        turn_buttons = QHBoxLayout()
        self.replay_button = QPushButton("Replay selected")
        self.evidence_button = QPushButton("Show selected evidence")
        self.replay_button.clicked.connect(self._replay_row)
        self.evidence_button.clicked.connect(lambda: self.tabs.setCurrentIndex(2))
        turn_buttons.addWidget(self.replay_button)
        turn_buttons.addWidget(self.evidence_button)
        turns_layout.addLayout(turn_buttons)
        self.tabs.addTab(turns_page, "Moments")
        self.evidence = self._browser()
        self.tabs.addTab(self.evidence, "Details")
        self.research = self._browser()
        self.research.setHtml(research_html())
        self.research_dialog = QDialog(self)
        self.research_dialog.setWindowTitle("Research and sources")
        self.research_dialog.resize(640, 650)
        QVBoxLayout(self.research_dialog).addWidget(self.research)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.disclosure)
        for combo in (self.discipline, self.view, self.range_box):
            combo.currentIndexChanged.connect(self.invalidate)
        self.course.textEdited.connect(self.invalidate)
        self.comparable.toggled.connect(self.invalidate)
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
                "options": self.options_dialog.show,
                "track": self.track_requested.emit,
            }
            if not self.job and url.path() in actions:
                actions[url.path()]()
        elif url.scheme() == "finding":
            report = self._displayed()
            finding = (
                next((f for f in report.findings if f.id == url.path()), None) if report else None
            )
            if finding:
                self.evidence.setHtml(finding_html(report, finding))
                self.tabs.setCurrentIndex(2)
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
            comparable_turns=self.comparable.isChecked(),
        )

    def set_document(self, document):
        self._generation += 1
        self.cancel()
        self._refresh_timer.stop()
        self.document = document
        self.track = self.preview = self.report = self.partial = None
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
        self.comparable.setChecked(False)
        discipline = document.data.run.discipline if document else ""
        self.discipline.setCurrentIndex(max(0, self.discipline.findData(discipline)))
        if document:
            try:
                saved = load_feedback(document.video_path)
                if saved:
                    self.report, self.partial = saved.report, saved.partial_report
                    self._analysis_error, self._error_fingerprint = (
                        saved.analysis_error,
                        saved.error_fingerprint,
                    )
                    self.discipline.setCurrentIndex(
                        self.discipline.findData(saved.context.discipline)
                    )
                    self.view.setCurrentIndex(self.view.findData(saved.context.view))
                    self.course.setText(saved.context.course_context)
                    self.comparable.setChecked(saved.context.comparable_turns)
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
        self.status.setText("Track the skier to inspect evidence." if document else "Open a video.")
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
        self.preview = None
        self._controls()
        self._render()
        self._refresh_timer.start()

    def refresh(self):
        self._refresh_timer.stop()
        context = self.context()
        if context is None:
            self.preview = None
            self.status.setText("Confirm GS or SL and choose a valid video range.")
        elif self.track is None:
            self.preview = None
            self.status.setText("Track the skier first. Local evidence works offline.")
        else:
            try:
                self.preview = make_report(
                    self.document.video_path,
                    self.track,
                    self.document.data,
                    self._times,
                    context,
                    self.model,
                )
                self.status.setText("Quick review ready.")
                if self.report and self.report.status == "local":
                    self.report = self.preview
                if self.partial and self.partial.fingerprint != self.preview.fingerprint:
                    self.partial = None
            except (ValueError, IndexError, OSError):
                self.preview = None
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
                        partial_report=self.partial,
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
        self.settings.setValue("feedback/model", dialog.model.text().strip() or DEFAULT_MODEL)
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
            self.status.setText("Add an OpenAI API key in AI settings to analyse the video.")
            return
        # Configuration may change the model/fingerprint; refresh before snapshotting.
        self.refresh()
        if self.preview is None:
            return
        seed = self.preview
        if (
            self.partial
            and self.partial.status == "partial"
            and self.partial.fingerprint == self.preview.fingerprint
        ):
            seed = self.partial
        self._show_local = False
        self._analysis_error = self._error_fingerprint = ""
        self.partial = seed.model_copy(deep=True)
        self.tabs.setCurrentIndex(0)
        self._generation += 1
        token = self._generation
        job = FeedbackJob(
            self.document.video_path,
            self.track,
            seed,
            self._api_key,
            self.model,
            self,
        )
        self.job = job
        job.progress.connect(lambda text, done, total: self._progress(token, text, done, total))
        job.updated.connect(lambda report: self._updated(token, report))
        job.succeeded.connect(lambda report: self._succeeded(token, report))
        job.failed.connect(lambda message: self._failed(token, message))
        job.finished.connect(lambda: self._finished(job))
        self.progress.setRange(0, request_estimate(self.preview, self.model)[1])
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText("Preparing selected original video frames…")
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

    def _progress(self, token, text, done, total):
        if self._current(token):
            self.status.setText(f"{text} · {done}/{total} batches")
            self.progress.setRange(0, total)
            self.progress.setValue(done)

    def _updated(self, token, report):
        if self._current(token):
            self.partial = report
            self._persist()
            self._render()

    def _succeeded(self, token, report):
        if self._current(token):
            self.report, self.partial = report, None
            self._analysis_error = self._error_fingerprint = ""
            self.status.setText("Feedback ready. Observations and coaching cues need coach review.")
            self._persist()
            self._render()

    def _failed(self, token, message):
        if token == self._generation:
            self._analysis_error = message or "Analysis stopped. Completed results are kept."
            self._error_fingerprint = self.preview.fingerprint if self.preview else ""
            self.status.setText(
                message or "Analysis cancelled. Completed batches and previous report kept."
            )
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
        return self.partial or self.report or self.preview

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
        self.overview.setHtml(overview_html(report, outdated, error, self.job is not None))
        self.turns.blockSignals(True)
        self.turns.setRowCount(len(report.evidence) if report else 0)
        if report:
            for row, span in enumerate(report.evidence):
                origin = {
                    "marker": "Marked edge changes",
                    "body_transition": "Body estimate",
                    "window": "Time window",
                }[span.boundary]
                for col, value in enumerate(
                    (
                        span.label,
                        f"{span.start_time:.2f}–{span.end_time:.2f}",
                        origin,
                        span.quality.assessment,
                    )
                ):
                    self.turns.setItem(row, col, QTableWidgetItem(value))
        self.turns.blockSignals(False)
        self.evidence.setHtml(evidence_html(report))

    def _controls(self):
        busy = self.job is not None
        valid = self.context() is not None
        self.track_button.setEnabled(self.document is not None and not busy)
        self.local_button.setEnabled(valid and not busy)
        for widget in (self.discipline, self.view, self.range_box, self.course, self.comparable):
            widget.setEnabled(self.document is not None and not busy)
        self.settings_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.cancel_button.setVisible(busy)
        self.track_button.setVisible(self.track is None)
        self.options_action.setEnabled(not busy)
        self.copy_button.setEnabled(self._displayed() is not None)
        images, batches, cost = (
            request_estimate(self.preview, self.model) if self.preview else (0, 0, "")
        )
        self.analyse_button.setEnabled(valid and not busy and batches > 0)
        short_cost = cost.split(" (")[0] if cost.startswith("about USD") else "check API pricing"
        self.estimate.setText(
            f"{self.model} | {short_cost}" if batches else "Quick review works offline."
        )
        self.estimate.setToolTip(
            f"{images} original images | {batches} requests | {cost}. "
            "Estimated pricing checked 26 Oct 2026; actual billing may differ."
        )
        self.replay_button.setEnabled(self._displayed() is not None)
        self.evidence_button.setEnabled(self._displayed() is not None)

    def _selected(self, row=None):
        report = self._displayed()
        row = self.turns.currentRow() if row is None else row
        return report.evidence[row] if report and 0 <= row < len(report.evidence) else None

    def _seek_row(self, row, _col):
        span = self._selected(row)
        if span:
            self.seek_requested.emit(span.start_frame)

    def _replay_row(self):
        span = self._selected()
        if span:
            self.loop_requested.emit(span.start_frame, span.end_frame)

    def _select_evidence(self):
        span = self._selected()
        self.evidence.setHtml(evidence_html(self._displayed(), span.id if span else None))
