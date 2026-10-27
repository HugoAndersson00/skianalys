from dataclasses import replace
from pathlib import Path

import pytest
from conftest import write_video
from PySide6.QtCore import QSettings

from skianalys.core.clipdata import load_clip_data
from skianalys.core.garmin.library import SessionLibrary
from skianalys.core.garmin.models import CameraCalibration, GarminBinding
from skianalys.ui.main_window import MainWindow

FIXTURE = Path(__file__).parent / "fixtures" / "garmin" / "training-session.fit"


@pytest.fixture
def garmin_window(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("garmin/default_skier", "Hugo A")
    window = MainWindow(settings)
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


@pytest.fixture
def camera_video(tmp_path):
    path = tmp_path / "Hugo A.mp4"
    # Write real MP4 metadata through PyAV, rather than mocking the timestamp parser.
    return write_video(
        path,
        [round(i * 1000 / 30) for i in range(90)],
        metadata={"creation_time": "2026-10-25T09:00:06.000000Z"},
    )


def open_shown(qtbot, window, video):
    window.open_video(video)
    qtbot.waitUntil(lambda: window.playback.shown_index == 0)


def import_recording(qtbot, window):
    panel = window.garmin_panel
    panel.start_import(FIXTURE, "Hugo A")
    qtbot.waitUntil(lambda: panel.job is None, timeout=10000)
    return panel


def test_direct_fit_import_automatic_match_and_readout(qtbot, garmin_window, camera_video):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    assert window.playback.info.capture.timestamp.startswith("2026-10-25T09:00:06")
    panel = import_recording(qtbot, window)
    assert panel.binding.interval_id == "run-001"
    assert panel.binding.offset_ms == -1000
    assert panel.binding.alignment_source == "automatic"
    assert "Estimated" in panel.status.text()
    assert "146 bpm" in panel.readout.text()
    assert panel.track.interval.kind == "run"
    assert panel.run_box.count() == 4  # prompt, inspection, complete run, incomplete run
    assert window.garmin_dock.isVisible()
    assert (camera_video.parent / ".skianalys/garmin").is_dir()


def test_frame_nudging_undo_redo_and_reopening(qtbot, garmin_window, camera_video):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = import_recording(qtbot, window)
    expected = -1000 + round(window.playback.info.time_of(1) * 1000)
    panel.nudge_frames(1)
    assert panel.binding.offset_ms == expected
    assert panel.binding.alignment_source == "manual"
    window.document.undo_stack.undo()
    assert panel.binding.offset_ms == -1000
    window.document.undo_stack.redo()
    assert panel.binding.offset_ms == expected
    window.close_video()
    assert load_clip_data(camera_video).garmin.offset_ms == expected
    open_shown(qtbot, window, camera_video)
    assert window.document.data.garmin.offset_ms == expected
    assert window.document.data.garmin.alignment_source == "manual"


def test_missing_timestamp_supports_midrun_frame_matching(qtbot, garmin_window, tmp_path):
    video = write_video(tmp_path / "Hugo A.mp4", [round(i * 1000 / 30) for i in range(90)])
    open_shown(qtbot, garmin_window, video)
    panel = import_recording(qtbot, garmin_window)
    assert panel.binding is None
    panel.run_box.setCurrentIndex(panel.run_box.findData("run-001"))
    assert panel.binding.alignment_source == "unverified"
    assert "146 bpm" not in panel.readout.text()
    sample = next(s for s in panel.track.samples if s.heart_rate_bpm == 146)
    panel._sample_chosen(sample, False)
    assert panel.run_time_box.value() == 1.0
    panel.match_frame()
    assert panel.binding.offset_ms == -1000
    assert panel.binding.alignment_source == "manual"
    assert "146 bpm" in panel.readout.text()
    assert not panel.reset_button.isEnabled()
    saved = panel.binding
    panel.reset_automatic()
    assert panel.binding == saved


def test_slider_drag_is_a_single_undo_step(qtbot, garmin_window, camera_video):
    open_shown(qtbot, garmin_window, camera_video)
    panel = import_recording(qtbot, garmin_window)
    stack = garmin_window.document.undo_stack
    before = stack.count()
    panel._slider_pressed()
    panel.slider.setValue(10)
    panel.slider.setValue(20)
    panel.slider.setValue(30)
    panel._slider_released()
    assert panel.binding.offset_ms == -700
    assert stack.count() == before + 1
    stack.undo()
    assert panel.binding.offset_ms == -1000


def test_camera_correction_reused_for_other_clips_but_not_manual_ones(
    qtbot,
    garmin_window,
    camera_video,
    tmp_path,
):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = import_recording(qtbot, window)
    panel._set_offset(-1250)
    panel.use_for_camera()
    assert panel.binding.offset_ms == -1250
    assert (
        panel.library.calibration(panel.session.session_id, "Default camera").correction_ms == 250
    )
    second = write_video(
        tmp_path / "Hugo A (2).mp4",
        [round(i * 1000 / 30) for i in range(90)],
        metadata={"creation_time": "2026-10-25T09:00:06Z"},
    )
    open_shown(qtbot, window, second)
    assert window.document.data.garmin.offset_ms == -1250
    panel._set_offset(-1800)
    library = panel.library
    session_id = panel.session.session_id
    library.set_calibration(session_id, "Default camera", CameraCalibration(correction_ms=500))
    window.close_video()
    open_shown(qtbot, window, second)
    assert panel.binding.offset_ms == -1800
    open_shown(qtbot, window, camera_video)
    assert panel.binding.offset_ms == -1250  # the first manual alignment is also preserved


def test_new_camera_calibration_updates_saved_automatic_clip_on_open(
    qtbot,
    garmin_window,
    camera_video,
):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = import_recording(qtbot, window)
    panel.library.set_calibration(
        panel.session.session_id,
        "Default camera",
        CameraCalibration(correction_ms=500),
    )
    window.close_video()
    open_shown(qtbot, window, camera_video)
    assert panel.binding.offset_ms == -1500
    assert panel.binding.alignment_source == "automatic"


def test_ambiguous_runs_do_not_auto_attach(qtbot, garmin_window, camera_video):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = window.garmin_panel
    session = SessionLibrary(camera_video.parent).import_fit(FIXTURE, "Hugo A")
    # Two possible watch sessions should produce a choice, not a silent association.
    panel.sessions = [session, replace(session, session_id="another-recording")]
    panel.auto_match()
    assert panel.binding is None
    assert "Several runs" in panel.status.text()


def test_skier_mismatch_requires_manual_selection(qtbot, garmin_window, camera_video):
    open_shown(qtbot, garmin_window, camera_video)
    panel = garmin_window.garmin_panel
    SessionLibrary(camera_video.parent).import_fit(FIXTURE, "Erik")
    panel.refresh_library(auto_match=True)
    assert panel.binding is None
    assert "No run on Hugo A's watch" in panel.status.text()


def test_phone_clip_matches_by_time_and_takes_the_wearer(qtbot, garmin_window, tmp_path):
    # A phone names its files 'IMG_…': no skier, so the recording time decides.
    video = write_video(
        tmp_path / "IMG_0042.mp4",
        [round(i * 1000 / 30) for i in range(90)],
        metadata={"creation_time": "2026-10-25T09:00:06.000000Z"},
    )
    open_shown(qtbot, garmin_window, video)
    assert garmin_window.document.data.run.athlete == ""
    panel = import_recording(qtbot, garmin_window)
    assert panel.binding.interval_id == "run-001"
    assert garmin_window.document.data.run.athlete == "Hugo A"
    garmin_window.document.undo_stack.undo()  # the skier, then the link, undo separately
    assert garmin_window.document.data.run.athlete == ""


def test_playback_gap_clears_readout_and_gps_dot(qtbot, garmin_window, camera_video):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = import_recording(qtbot, window)
    window.playback.seek(60)  # video 2 s -> run's missing UTC 09:00:08 sample
    qtbot.waitUntil(lambda: window.playback.shown_index == 60)
    qtbot.waitUntil(lambda: "No sample here" in panel.readout.text())
    assert "146 bpm" not in panel.readout.text()
    assert len(panel.plots.dot.points()) == 0


def test_graph_sample_seek_and_shift_anchor(qtbot, garmin_window, camera_video):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = import_recording(qtbot, window)
    sample = next(s for s in panel.track.samples if s.heart_rate_bpm == 146)
    window.playback.seek(20)
    qtbot.waitUntil(lambda: window.playback.shown_index == 20)
    panel._sample_chosen(sample, False)
    qtbot.waitUntil(lambda: window.playback.shown_index == 0)
    panel._sample_chosen(sample, True)
    assert panel.run_time_box.value() == 1.0
    assert window.playback.shown_index == 0


def test_import_finishing_after_video_switch_does_not_attach_old_folder(
    qtbot,
    garmin_window,
    camera_video,
    tmp_path,
):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = window.garmin_panel
    session = SessionLibrary(camera_video.parent).import_fit(FIXTURE, "Hugo A")
    other_folder = tmp_path / "other"
    other_folder.mkdir()
    other = write_video(other_folder / "Erik.mp4", [0, 33, 66])
    open_shown(qtbot, window, other)
    panel._import_done(session, camera_video.parent)
    assert panel.binding is None and not panel.sessions


def test_missing_session_preserves_the_saved_link_and_video(qtbot, garmin_window, camera_video):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    binding = GarminBinding("missing-session", "a" * 64, "run-001", -1000)
    window.document.set_garmin(binding)
    assert panel_status(window).startswith("Cannot load")
    assert window.document.data.garmin == binding
    assert window.playback.info.frame_count == 90


def panel_status(window):
    return window.garmin_panel.status.text()


def test_vfr_nudge_uses_local_frame_interval(qtbot, garmin_window, tmp_path):
    video = write_video(tmp_path / "Hugo A.mp4", [0, 33, 100, 117, 200])
    open_shown(qtbot, garmin_window, video)
    panel = import_recording(qtbot, garmin_window)
    panel.run_box.setCurrentIndex(panel.run_box.findData("run-001"))
    garmin_window.playback.seek(2)
    qtbot.waitUntil(lambda: garmin_window.playback.shown_index == 2)
    panel._set_offset(-1000)
    panel.nudge_frames(1)
    assert panel.binding.offset_ms == -983
    panel.nudge_frames(-1)
    assert panel.binding.offset_ms == -1050


def test_invalid_import_keeps_existing_binding(qtbot, garmin_window, camera_video, tmp_path):
    open_shown(qtbot, garmin_window, camera_video)
    panel = import_recording(qtbot, garmin_window)
    binding = panel.binding
    broken = tmp_path / "broken.fit"
    broken.write_bytes(b"corrupt")
    panel.start_import(broken, "Hugo A")
    qtbot.waitUntil(lambda: panel.job is None)
    assert panel.binding == binding
    assert panel.import_button.isEnabled()


def test_original_timing_markers_and_video_compare_are_not_replaced(
    qtbot,
    garmin_window,
    camera_video,
):
    open_shown(qtbot, garmin_window, camera_video)
    marker = garmin_window.document.add_marker("gate", 10)
    panel = import_recording(qtbot, garmin_window)
    panel._set_offset(-1200)
    assert garmin_window.document.data.marker(marker.id).frame == 10
    assert garmin_window.document.data.run.athlete == "Hugo A"


def test_repeated_offset_changes_reuse_track_and_graph_items(
    qtbot,
    garmin_window,
    camera_video,
):
    open_shown(qtbot, garmin_window, camera_video)
    panel = import_recording(qtbot, garmin_window)
    track = panel.track
    plot = panel.plots.plots[0]
    items = len(panel.plots.gps.getPlotItem().items)
    first_time = plot.listDataItems()[0].xData[0]
    for offset in range(-990, -800, 10):
        panel._set_offset(offset)
    assert panel.track is track
    assert panel.plots.plots[0] is plot
    assert len(panel.plots.gps.getPlotItem().items) == items
    assert plot.listDataItems()[0].xData[0] != first_time


def test_vfr_boundary_nudges_use_the_nearest_real_frame_interval(
    qtbot,
    garmin_window,
    tmp_path,
):
    video = write_video(tmp_path / "Hugo A.mp4", [0, 33, 100, 117, 200])
    open_shown(qtbot, garmin_window, video)
    panel = import_recording(qtbot, garmin_window)
    panel.run_box.setCurrentIndex(panel.run_box.findData("run-001"))
    garmin_window.playback.seek(4)
    qtbot.waitUntil(lambda: garmin_window.playback.shown_index == 4)
    panel._set_offset(-1000)
    panel.nudge_frames(1)
    assert panel.binding.offset_ms == -917
    panel.nudge_frames(-1)
    assert panel.binding.offset_ms == -1000


def test_garmin_graphs_follow_palette_changes(qtbot, garmin_window, camera_video):
    from PySide6.QtGui import QColor, QPalette

    open_shown(qtbot, garmin_window, camera_video)
    panel = import_recording(qtbot, garmin_window)
    palette = QPalette(panel.palette())
    palette.setColor(QPalette.ColorRole.Base, QColor("#fafafa"))
    panel.setPalette(palette)
    qtbot.waitUntil(lambda: panel.plots.graphs.backgroundBrush().color() == QColor("#fafafa"))
    assert panel.binding is not None
    assert panel.plots.playhead.time == 0.0
    assert len(panel.plots.dot.points()) == 1


def test_camera_reuse_does_not_push_commands_during_undo(
    qtbot,
    garmin_window,
    camera_video,
):
    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = import_recording(qtbot, window)
    stack = window.document.undo_stack
    panel._set_offset(-1250)
    panel.use_for_camera()
    count = stack.count()
    stack.undo()
    assert panel.binding.alignment_source == "manual"
    stack.undo()
    assert panel.binding.offset_ms == -1000
    assert stack.count() == count
    assert stack.index() == 1
    stack.undo()
    assert panel.binding is None
    stack.redo()
    assert panel.binding.offset_ms == -1000
    window.close_video()
    open_shown(qtbot, window, camera_video)
    assert panel.binding.offset_ms == -1250  # refresh only when opening the saved estimate


def test_named_camera_can_match_a_clip_before_a_run_is_linked(
    qtbot,
    garmin_window,
    camera_video,
):
    from skianalys.core.garmin.alignment import CaptureMetadata

    window = garmin_window
    open_shown(qtbot, window, camera_video)
    panel = window.garmin_panel
    session = SessionLibrary(camera_video.parent).import_fit(FIXTURE, "Hugo A")
    panel.library.set_calibration(
        session.session_id,
        "Side camera",
        CameraCalibration("UTC", -94000),
    )
    window.document.info = replace(
        window.document.info,
        capture=CaptureMetadata("2026-10-25T09:01:40Z"),
    )
    panel.refresh_library(auto_match=True)
    assert panel.binding is None
    index = panel.camera_box.findText("Side camera")
    assert index >= 0
    panel.camera_box.setCurrentIndex(index)
    panel.camera_box.activated.emit(index)
    assert panel.binding is not None
    assert panel.binding.camera_id == "Side camera"
    assert panel.binding.offset_ms == -1000
