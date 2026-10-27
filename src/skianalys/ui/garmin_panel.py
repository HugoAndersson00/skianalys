"""Garmin import, automatic matching, saved alignment, and synchronized readouts."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.garmin.alignment import (
    AmbiguousCaptureTime,
    CaptureMetadata,
    CaptureTimeError,
    GarminTrack,
    matching_runs,
)
from skianalys.core.garmin.library import SessionLibrary
from skianalys.core.garmin.models import CameraCalibration, GarminBinding
from skianalys.ui.garmin_job import GarminImportJob
from skianalys.ui.garmin_plots import GarminPlots


class GarminPanel(QWidget):
    seek_requested = Signal(int)
    activate_requested = Signal()
    message = Signal(str)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.document = None
        self.library = None
        self.sessions = []
        self.session = None
        self.track = None
        self.job = None
        self.frame = 0
        self._loading = False
        self._cache = {}
        self._tracks = {}
        self._slider_active = False
        self._slider_base = 0
        self._slider_token = None
        self._anchor_picked = False
        self._pending = False
        self.import_button = QPushButton("Import watch FIT…")
        self.import_button.clicked.connect(self.import_dialog)
        self.cancel_button = QPushButton("Cancel import")
        self.cancel_button.clicked.connect(lambda: self.job.cancel() if self.job else None)
        self.cancel_button.hide()
        self.skier_button = QToolButton()
        self.skier_button.setText("Skier…")
        menu = QMenu(self)
        menu.addAction("Set default watch wearer…", self.set_default_skier)
        menu.addAction("Change this session's skier…", self.change_owner)
        self.skier_button.setMenu(menu)
        self.skier_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        actions = QHBoxLayout()
        actions.addWidget(self.import_button, 1)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.skier_button)
        self.session_box = QComboBox()
        self.session_box.setMinimumContentsLength(16)
        self.session_box.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.run_box = QComboBox()
        self.owner_label = QLabel()
        self.owner_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status = QLabel("Open a video, then import a recording from the watch.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Session", self.session_box)
        form.addRow("Run", self.run_box)
        form.addRow("Skier", self.owner_label)
        self.session_box.currentIndexChanged.connect(self._session_selected)
        self.run_box.currentIndexChanged.connect(self._run_selected)

        self.camera_toggle = QToolButton()
        self.camera_toggle.setText("Camera settings")
        self.camera_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.camera_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.camera_toggle.setCheckable(True)
        self.camera_toggle.toggled.connect(self._toggle_camera)
        self.camera_settings = QWidget()
        camera_form = QFormLayout(self.camera_settings)
        camera_form.setContentsMargins(0, 0, 0, 0)
        self.camera_box = QComboBox()
        self.camera_box.setEditable(True)
        self.camera_box.addItem("Default camera")
        self.zone_box = QComboBox()
        self.zone_box.setEditable(True)
        self.zone_box.addItems(
            [
                "Europe/Stockholm",
                "Europe/Oslo",
                "UTC",
                "Europe/Zurich",
                "America/Denver",
                "America/Vancouver",
            ]
        )
        self.fold_box = QComboBox()
        self.fold_box.addItem("Choose repeated clock time…", None)
        self.fold_box.addItem("First occurrence", 0)
        self.fold_box.addItem("Second occurrence", 1)
        self.fold_box.hide()
        self.capture_label = QLabel()
        self.capture_label.setWordWrap(True)
        self.capture_label.setTextFormat(Qt.TextFormat.PlainText)
        camera_form.addRow("Camera", self.camera_box)
        camera_form.addRow("Timezone", self.zone_box)
        camera_form.addRow("DST", self.fold_box)
        camera_form.addRow(self.capture_label)
        self.camera_settings.hide()
        self.camera_box.activated.connect(self._camera_changed)
        self.camera_box.lineEdit().editingFinished.connect(self._camera_changed)
        self.zone_box.activated.connect(self._camera_settings_changed)
        self.zone_box.lineEdit().editingFinished.connect(self._camera_settings_changed)
        self.fold_box.currentIndexChanged.connect(self._camera_settings_changed)

        self.align_group = QGroupBox("Video alignment")
        align_layout = QVBoxLayout(self.align_group)
        offset_row = QHBoxLayout()
        self.offset_box = QDoubleSpinBox()
        self.offset_box.setRange(-86400, 86400)
        self.offset_box.setDecimals(3)
        self.offset_box.setSuffix(" s")
        self.offset_box.setToolTip(
            "Video time = run time + offset. Negative for a clip starting mid-run."
        )
        self.offset_box.editingFinished.connect(self._offset_edited)
        offset_row.addWidget(QLabel("Offset"))
        offset_row.addWidget(self.offset_box, 1)
        for text, frames in (("−1 frame", -1), ("+1 frame", 1)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, n=frames: self.nudge_frames(n))
            offset_row.addWidget(button)
        align_layout.addLayout(offset_row)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(-1000, 1000)
        self.slider.setToolTip("Fine adjustment: up to 10 seconds earlier/later, in 10 ms steps.")
        self.slider.sliderPressed.connect(self._slider_pressed)
        self.slider.valueChanged.connect(self._slider_changed)
        self.slider.sliderReleased.connect(self._slider_released)
        align_layout.addWidget(self.slider)
        anchor_row = QHBoxLayout()
        self.run_time_box = QDoubleSpinBox()
        self.run_time_box.setDecimals(3)
        self.run_time_box.setSuffix(" s")
        self.run_time_box.valueChanged.connect(self._anchor_edited)
        self.match_button = QPushButton("Match this frame")
        self.match_button.setToolTip(
            "Choose the run time for the paused frame. Shift-click a graph or GPS point "
            "to choose a recorded sync point without moving the video."
        )
        self.match_button.clicked.connect(self.match_frame)
        anchor_row.addWidget(QLabel("Run time"))
        anchor_row.addWidget(self.run_time_box, 1)
        anchor_row.addWidget(self.match_button)
        align_layout.addLayout(anchor_row)
        reset_row = QHBoxLayout()
        self.reset_button = QPushButton("Reset to automatic")
        self.reset_button.clicked.connect(self.reset_automatic)
        self.camera_button = QPushButton("Use for camera")
        self.camera_button.setToolTip(
            "Reuse this clock correction for this camera in this training session. "
            "Other manually adjusted clips keep their offsets."
        )
        self.camera_button.clicked.connect(self.use_for_camera)
        self.unlink_button = QPushButton("Unlink")
        self.unlink_button.clicked.connect(self.unlink)
        for widget in (self.reset_button, self.camera_button, self.unlink_button):
            reset_row.addWidget(widget)
        align_layout.addLayout(reset_row)
        self.readout = QLabel("No Garmin run linked.")
        self.readout.setWordWrap(True)
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.plots = GarminPlots()
        self.plots.sample_chosen.connect(self._sample_chosen)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.addLayout(actions)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addWidget(self.camera_toggle)
        layout.addWidget(self.camera_settings)
        layout.addWidget(self.align_group)
        layout.addWidget(self.readout)
        layout.addWidget(self.plots, 1)
        self._cooldown = QTimer(self)
        self._cooldown.setSingleShot(True)
        self._cooldown.setInterval(80)
        self._cooldown.timeout.connect(self._flush_frame)
        self.align_group.setEnabled(False)
        self.import_button.setEnabled(False)

    @property
    def binding(self):
        return self.document.data.garmin if self.document else None

    @property
    def capture(self):
        return (self.document.info.capture if self.document else None) or CaptureMetadata()

    def set_document(self, document):
        if self.document:
            self.document.garmin_changed.disconnect(self._restore_binding)
            self.document.run_changed.disconnect(self._skier_changed)
        self._cooldown.stop()
        self._pending = False
        self.document = document
        self.library = SessionLibrary(document.video_path.parent) if document else None
        self.session = self.track = None
        self.frame = 0
        self._anchor_picked = False
        self._cache = {}
        self._tracks = {}
        self._loading = True
        self.camera_box.clear()
        self.camera_box.addItem(self.capture.camera)
        self.zone_box.setCurrentText("Europe/Stockholm")
        self.fold_box.setCurrentIndex(0)
        self.fold_box.hide()
        self._loading = False
        self.import_button.setEnabled(document is not None and self.job is None)
        if document:
            document.garmin_changed.connect(self._restore_binding)
            document.run_changed.connect(self._skier_changed)
        self.refresh_library(auto_match=True)

    def refresh_library(self, auto_match=False):
        self._loading = True
        self.session_box.clear()
        self.session_box.addItem("Choose a session…", None)
        self.run_box.clear()
        self.run_box.addItem("Choose a run…", None)
        self.sessions = []
        errors = []
        try:
            if self.library:
                self.sessions, errors = self.library.sessions()
            for session in self.sessions:
                stamp = datetime.fromtimestamp(session.start_utc_ms / 1000, UTC)
                self.session_box.addItem(
                    f"{stamp:%Y-%m-%d %H:%M} UTC · {session.owner}",
                    session.source_sha256,
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(str(error))
        camera = self.camera_box.currentText().strip() or self.capture.camera
        names = {camera, self.capture.camera}
        if self.library:
            try:
                for session in self.sessions:
                    names.update(self.library.camera_names(session.session_id))
            except (OSError, ValueError, TypeError, KeyError):
                pass  # An unreadable profile file is reported by matching/selection.
        self.camera_box.clear()
        self.camera_box.addItems(sorted(names))
        self.camera_box.setCurrentText(camera)
        self._loading = False
        self._refresh_automatic_binding()
        self._restore_binding()
        if auto_match and self.document and self.binding is None:
            self.auto_match()
        if errors:
            self.status.setText(
                "Some stored Garmin data could not be read. Import/relink the original FIT."
            )
            self.status.setToolTip("\n".join(errors))
        if not self.document:
            self.status.setText("Open a video, then import a recording from the watch.")

    def _load_session(self, checksum):
        if checksum not in self._cache:
            self._cache[checksum] = self.library.load(checksum)
        return self._cache[checksum]

    def _select_boxes(self, session, interval_id=None):
        self._loading = True
        self.session_box.setCurrentIndex(self.session_box.findData(session.source_sha256))
        self.run_box.clear()
        self.run_box.addItem("Choose a run…", None)
        for interval in session.intervals:
            self.run_box.addItem(interval.label, interval.interval_id)
        self.run_box.setCurrentIndex(max(0, self.run_box.findData(interval_id)))
        self.owner_label.setText(session.owner)
        self._loading = False

    def _refresh_automatic_binding(self):
        """Refresh saved estimates on open/import, never inside an undo/redo callback."""
        binding = self.binding
        if not binding or binding.alignment_source != "automatic":
            return
        try:
            session = self._load_session(binding.source_sha256)
            if session.session_id != binding.session_id:
                return
            interval = session.interval(binding.interval_id)
            if interval is None:
                return
            calibration = self.library.calibration(session.session_id, binding.camera_id)
            new_offset = binding.offset_ms
            with suppress(CaptureTimeError):
                new_offset = (
                    interval.start_utc_ms
                    - self.capture.utc_ms(calibration.timezone, binding.capture_fold)
                    - calibration.correction_ms
                )
            updated = replace(
                binding,
                offset_ms=new_offset,
                camera_correction_ms=calibration.correction_ms,
            )
            if updated != binding:
                self.document.set_garmin(updated)
        except (OSError, ValueError, TypeError, KeyError):
            pass  # Keep the saved link; the panel provides import/relink recovery.

    def _restore_binding(self):
        binding = self.binding
        self.session = self.track = None
        self.align_group.setEnabled(False)
        if self.document and binding:
            try:
                session = self._load_session(binding.source_sha256)
                if session.session_id != binding.session_id:
                    raise ValueError("Stored session ID differs from the clip link.")
                calibration = self.library.calibration(session.session_id, binding.camera_id)
                key = (binding.source_sha256, binding.interval_id)
                if key not in self._tracks:
                    self._tracks[key] = GarminTrack(session, binding.interval_id)
                self.track = self._tracks[key]
                self.session = session
                self._select_boxes(session, binding.interval_id)
                self._loading = True
                self.camera_box.clear()
                self.camera_box.addItems(
                    sorted(
                        set(self.library.camera_names(session.session_id) + [binding.camera_id]),
                    )
                )
                self.camera_box.setCurrentText(binding.camera_id)
                self.zone_box.setCurrentText(calibration.timezone)
                self.fold_box.setCurrentIndex(max(0, self.fold_box.findData(binding.capture_fold)))
                bound = max(86400, abs(binding.offset_ms / 1000) + 60)
                self.offset_box.setRange(-bound, bound)
                self.offset_box.setValue(binding.offset_ms / 1000)
                if not self._slider_active:
                    self._slider_base = binding.offset_ms
                    self.slider.setValue(0)
                self.run_time_box.setMaximum(self.track.interval.duration_ms / 1000)
                self._loading = False
                labels = {
                    "automatic": "Estimated from camera time",
                    "manual": "Manually adjusted",
                    "unverified": "Needs alignment: choose a run time and match this frame.",
                }
                self.status.setText(labels[binding.alignment_source])
                self.capture_label.setText(
                    f"{self.capture.source}: {self.capture.timestamp}"
                    if self.capture.timestamp
                    else "No recording timestamp. Manual frame matching is available."
                )
                self.reset_button.setEnabled(bool(self.capture.timestamp))
                self.camera_button.setEnabled(
                    bool(self.capture.timestamp) and binding.alignment_source != "unverified"
                )
                self.align_group.setEnabled(True)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.status.setText(
                    "Cannot load the linked Garmin session. Import/relink its original FIT."
                )
                self.status.setToolTip(str(error))
        else:
            self.owner_label.clear()
            self.status.setText(
                "Import a watch FIT or choose a session and run."
                if self.document
                else "Open a video, then import a recording from the watch."
            )
        self._loading = False
        self.plots.set_data(self.track, self.binding)
        if self.session:
            self.plots.set_course(self.session.metadata)
        self._refresh_frame()

    def _camera_name(self):
        return self.camera_box.currentText().strip() or self.capture.camera

    def auto_match(self):
        if not self.document or not self.library or self.binding is not None:
            return
        camera_id = self._camera_name()
        try:
            matches = matching_runs(
                self.sessions,
                self.capture,
                round(self.document.info.duration * 1000),
                self.document.data.run.athlete,
                camera_id,
                self.library.calibration,
                self.fold_box.currentData(),
            )
        except AmbiguousCaptureTime as error:
            self.camera_toggle.setChecked(True)
            self.fold_box.show()
            self.status.setText(str(error))
            return
        except (CaptureTimeError, OSError, ValueError, TypeError, KeyError) as error:
            self.status.setText(str(error))
            return
        athlete = self.document.data.run.athlete.strip()
        if len(matches) == 1:
            self.document.set_garmin(matches[0])
            if not athlete:
                # Matched by recording time alone: the clip shows the watch's wearer.
                owner = next(
                    s.owner for s in self.sessions if s.session_id == matches[0].session_id
                )
                self.document.set_run(replace(self.document.data.run, athlete=owner))
        elif len(matches) > 1:
            self.status.setText(
                "Several runs overlap this clip. Choose the matching session and run."
            )
        elif athlete:
            self.status.setText(
                f"No run on {athlete}'s watch overlaps this clip's recording time. "
                "Check the skier in the run details, or choose a run manually."
            )
        else:
            self.status.setText(
                "No watch run overlaps this clip's recording time. Choose a run manually."
            )

    def _session_selected(self, _index):
        if self._loading or not self.document:
            return
        checksum = self.session_box.currentData()
        if checksum is None:
            return
        try:
            chosen = self._load_session(checksum)
            if self.binding and self.binding.source_sha256 != checksum:
                self.document.set_garmin(None)
            self.session = chosen
            self.track = None
            self.plots.set_data(None, None)
            self.align_group.setEnabled(False)
            self._select_boxes(chosen)
            self.status.setText("Choose a run; inspection is listed separately.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status.setText(f"Cannot read session: {error}")

    def _run_selected(self, _index):
        if self._loading or self.session is None or not self.document:
            return
        interval_id = self.run_box.currentData()
        if interval_id is None:
            return
        interval = self.session.interval(interval_id)
        camera_id = self._camera_name()
        try:
            calibration = self.library.calibration(self.session.session_id, camera_id)
            capture = self.capture.utc_ms(calibration.timezone, self.fold_box.currentData())
            offset = interval.start_utc_ms - capture - calibration.correction_ms
            source = "automatic"
        except AmbiguousCaptureTime as error:
            self.fold_box.show()
            self.camera_toggle.setChecked(True)
            self.status.setText(str(error))
            calibration, offset, source = CameraCalibration(), 0, "unverified"
        except (CaptureTimeError, OSError, ValueError, TypeError, KeyError):
            calibration, offset, source = CameraCalibration(), 0, "unverified"
        self.document.set_garmin(
            GarminBinding(
                self.session.session_id,
                self.session.source_sha256,
                interval_id,
                offset,
                camera_id,
                source,
                calibration.correction_ms,
                self.fold_box.currentData(),
            )
        )

    def reset_automatic(self):
        if not self.binding:
            return
        try:
            calibration = self.library.calibration(self.binding.session_id, self.binding.camera_id)
            self.capture.utc_ms(calibration.timezone, self.fold_box.currentData())
        except AmbiguousCaptureTime as error:
            self.fold_box.show()
            self.camera_toggle.setChecked(True)
            self.status.setText(str(error))
            return
        except (CaptureTimeError, OSError, ValueError, KeyError, TypeError) as error:
            self.status.setText(str(error))
            return
        self._run_selected(self.run_box.currentIndex())

    def _set_offset(self, offset, merge_token=None):
        if self.binding:
            self.document.set_garmin(
                replace(self.binding, offset_ms=round(offset), alignment_source="manual"),
                merge_token,
            )

    def _offset_edited(self):
        if not self._loading:
            self._set_offset(self.offset_box.value() * 1000)

    def _slider_pressed(self):
        self._slider_active = True
        self._slider_base = self.binding.offset_ms if self.binding else 0
        self._slider_token = monotonic_ns()

    def _slider_changed(self, value):
        if not self._loading and self.binding:
            self._set_offset(
                self._slider_base + value * 10,
                self._slider_token if self._slider_active else None,
            )

    def _slider_released(self):
        self._slider_active = False
        self._slider_token = None
        self._restore_binding()

    def nudge_frames(self, frames):
        if not self.binding or not self.document:
            return
        info = self.document.info
        i = min(max(self.frame, 0), info.frame_count - 1)
        j = min(max(i + frames, 0), info.frame_count - 1)
        if i != j:
            delta = info.time_of(j) - info.time_of(i)
        elif info.frame_count > 1:
            left = info.frame_count - 2 if i == info.frame_count - 1 else 0
            delta = (info.time_of(left + 1) - info.time_of(left)) * (1 if frames > 0 else -1)
        else:
            return
        self._set_offset(self.binding.offset_ms + delta * 1000)

    def _anchor_edited(self, _value):
        if not self._loading:
            self._anchor_picked = True

    def match_frame(self):
        if self.binding and self.document:
            video_ms = round(self.document.info.time_of(self.frame) * 1000)
            self._set_offset(video_ms - round(self.run_time_box.value() * 1000))
            self._anchor_picked = False

    def _sample_chosen(self, sample, match):
        if not self.binding or not self.track:
            return
        if match or self.binding.alignment_source == "unverified":
            self.run_time_box.setValue(
                (sample.timestamp_ms - self.track.interval.start_utc_ms) / 1000,
            )
            self._anchor_picked = True
            self.status.setText(
                "Sync point chosen. Pause on its video frame, then Match this frame."
            )
            return
        seconds = self.track.video_time_ms(sample, self.binding.offset_ms) / 1000
        if 0 <= seconds <= self.document.info.duration:
            self.seek_requested.emit(self.document.info.index_at(seconds))
        else:
            self.status.setText(
                "That point is outside this clip. Shift-click it to choose a sync point."
            )

    def unlink(self):
        if self.document:
            self.document.set_garmin(None)

    def _toggle_camera(self, on):
        self.camera_settings.setVisible(on)
        self.camera_toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

    def _camera_changed(self, *_args):
        if self._loading:
            return
        if not self.binding:
            self.auto_match()
            return
        self.document.set_garmin(replace(self.binding, camera_id=self._camera_name()))
        if self.binding.alignment_source != "manual":
            self.reset_automatic()

    def _camera_settings_changed(self, *_args):
        if self._loading or not self.library:
            return
        if not self.binding:
            self.auto_match()
            return
        try:
            current = self.library.calibration(self.binding.session_id, self._camera_name())
            self.library.set_calibration(
                self.binding.session_id,
                self._camera_name(),
                replace(current, timezone=self.zone_box.currentText().strip()),
            )
            binding = replace(self.binding, capture_fold=self.fold_box.currentData())
            self.document.set_garmin(binding)
            if binding.alignment_source != "manual":
                self.reset_automatic()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status.setText(str(error))

    def use_for_camera(self):
        if not self.binding or not self.track:
            return
        try:
            zone = self.zone_box.currentText().strip()
            capture = self.capture.utc_ms(zone, self.binding.capture_fold)
            correction = self.track.interval.start_utc_ms - capture - self.binding.offset_ms
            calibration = CameraCalibration(zone, correction)
            self.library.set_calibration(
                self.binding.session_id, self.binding.camera_id, calibration
            )
            self.document.set_garmin(
                replace(
                    self.binding,
                    camera_correction_ms=correction,
                    alignment_source="manual",
                )
            )
            self.status.setText(
                "Camera correction saved for this session. Manual clip offsets are kept."
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status.setText(str(error))

    def _skier_changed(self):
        if self.binding and self.session:
            owner = " ".join(self.session.owner.split()).casefold()
            athlete = " ".join(self.document.data.run.athlete.split()).casefold()
            if owner != athlete:
                self.status.setText("The clip's skier differs from this watch session's wearer.")
        elif self.document:
            # Run edits can be emitted inside QUndoCommand.redo/undo.
            # Do not push another command until that operation has completed.
            QTimer.singleShot(0, self.auto_match)

    def set_default_skier(self):
        current = str(self.settings.value("garmin/default_skier", ""))
        text, ok = QInputDialog.getText(self, "Watch wearer", "Default skier name:", text=current)
        if ok and text.strip():
            self.settings.setValue("garmin/default_skier", text.strip())

    def change_owner(self):
        if self.session is None:
            return
        text, ok = QInputDialog.getText(
            self,
            "Watch wearer",
            "Who wore the watch for this session?",
            text=self.session.owner,
        )
        if ok and text.strip():
            try:
                self.library.set_owner(self.session.source_sha256, text.strip())
                self._cache.pop(self.session.source_sha256, None)
                self.refresh_library()
            except (OSError, ValueError) as error:
                self.status.setText(str(error))

    def import_dialog(self):
        if not self.document or self.job:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Garmin training session",
            "",
            "Original Garmin FIT (*.fit *.FIT)",
        )
        if not path:
            return
        owner = str(self.settings.value("garmin/default_skier", "")).strip()
        if not owner:
            owner, ok = QInputDialog.getText(
                self,
                "Watch wearer",
                "Who wears this watch? (remembered for future imports)",
                text=self.document.data.run.athlete,
            )
            if not ok or not owner.strip():
                return
            self.settings.setValue("garmin/default_skier", owner.strip())
        self.start_import(path, owner)

    def start_import(self, path, owner):
        if not self.document or self.job:
            return
        folder = self.document.video_path.parent
        job = GarminImportJob(folder, Path(path), owner, self)
        self.job = job
        self.import_button.setEnabled(False)
        self.cancel_button.show()
        self.status.setText("Importing the original FIT…")
        job.succeeded.connect(lambda session: self._import_done(session, folder))
        job.failed.connect(self.status.setText)
        job.finished.connect(lambda: self._import_finished(job))
        job.start()

    def _import_done(self, session, folder):
        if self.document and self.document.video_path.parent == folder:
            self._cache[session.source_sha256] = session
            self.refresh_library(auto_match=True)
            if self.binding is None:
                self.session = session
                self._select_boxes(session)
            self.activate_requested.emit()
        self.message.emit(f"Imported Garmin session for {session.owner}")

    def _import_finished(self, job):
        if self.job is job:
            self.job = None
            self.import_button.setEnabled(self.document is not None)
            self.cancel_button.hide()
        job.deleteLater()

    def shutdown(self):
        if self.job and self.job.isRunning():
            self.job.cancel()
            if not self.job.wait(5000):
                self.status.setText("Finishing import cancellation; close again shortly.")
                return False
        return True

    def show_frame(self, index):
        self.frame = max(0, index)
        if self.document:
            self.plots.playhead.set_time(
                self.document.info.time_of(self.frame)
                if self.binding and self.binding.alignment_source != "unverified"
                else None,
            )
        if self._cooldown.isActive():
            self._pending = True
        else:
            self._refresh_frame()
            self._cooldown.start()

    def _flush_frame(self):
        if self._pending:
            self._pending = False
            self._refresh_frame()
            self._cooldown.start()

    def _refresh_frame(self):
        if not self.track or not self.document or not self.binding:
            self.readout.setText("No Garmin run linked.")
            return
        video_ms = round(self.document.info.time_of(self.frame) * 1000)
        run_ms = video_ms - self.binding.offset_ms
        aligned = self.binding.alignment_source != "unverified"
        sample = self.track.at_video(video_ms, self.binding.offset_ms) if aligned else None

        def value(number, suffix, decimals=0):
            return "—" if number is None else f"{number:.{decimals}f} {suffix}"

        speed = sample.speed_mps * 3.6 if sample and sample.speed_mps is not None else None
        lines = [
            f"Speed {value(speed, 'km/h', 1)}    "
            f"HR {value(sample.heart_rate_bpm if sample else None, 'bpm')}",
            f"Elevation {value(sample.elevation_m if sample else None, 'm', 1)}"
            + (f"    Run {run_ms / 1000:.2f} s" if aligned else ""),
        ]
        if sample and sample.has_position:
            lines.append(f"GPS {sample.latitude_deg:.6f}, {sample.longitude_deg:.6f}")
        else:
            lines.append("GPS position unavailable")
        if sample:
            stamp = datetime.fromtimestamp(sample.timestamp_ms / 1000, UTC)
            quality = {0: "unavailable", 1: "last known", 2: "poor", 3: "usable", 4: "good"}
            lines.append(
                f"Recorded {stamp:%H:%M:%S} UTC · GPS {quality.get(sample.gps_quality, 'unknown')}"
            )
        else:
            lines.append("No sample here" if aligned else "Choose a sync point to align this clip.")
        self.readout.setText("\n".join(lines))
        if not self._anchor_picked and not self.run_time_box.hasFocus():
            self._loading = True
            self.run_time_box.setValue(
                min(max(run_ms / 1000, 0), self.track.interval.duration_ms / 1000)
            )
            self._loading = False
        self.plots.show_time(video_ms / 1000, sample)
