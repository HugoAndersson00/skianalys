import json
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from skianalys.core.clipdata import ClipData, load_clip_data, save_clip_data, sidecar_path
from skianalys.core.garmin.alignment import (
    AmbiguousCaptureTime,
    CaptureMetadata,
    CaptureTimeError,
    GarminTrack,
    matching_runs,
)
from skianalys.core.garmin.fit import ExportError, decode_fit
from skianalys.core.garmin.library import ImportCancelled, SessionLibrary
from skianalys.core.garmin.models import CameraCalibration, GarminBinding, GarminSession
from skianalys.core.video import probe

FIXTURE = Path(__file__).parent / "fixtures" / "garmin" / "training-session.fit"
EPOCH_MS = 1792918800000


@pytest.fixture
def session():
    metadata, rows = decode_fit(FIXTURE)
    return GarminSession.from_normalized(metadata, "Hugo A", rows)


def capture_at(milliseconds):
    return CaptureMetadata(datetime.fromtimestamp(milliseconds / 1000, UTC).isoformat())


def test_native_fit_decoder_and_units(session):
    assert session.session_id == "ski-example-20261025"
    assert [item.kind for item in session.intervals] == ["inspection", "run", "run"]
    assert session.intervals[-1].status == "incomplete"
    assert len(session.samples) == 13
    sample = next(item for item in session.samples if item.timestamp_ms == EPOCH_MS + 6000)
    assert sample.speed_mps == pytest.approx(11.125)
    assert sample.heart_rate_bpm == 146
    assert sample.latitude_deg == pytest.approx(60.0006)
    assert sample.elevation_m == pytest.approx(827.4)


def test_corrupt_fit_is_rejected(tmp_path):
    broken = tmp_path / "broken.fit"
    broken.write_bytes(b"not a FIT file")
    with pytest.raises(ExportError):
        decode_fit(broken)
    # Decoder must release its Windows file handle even on failure.
    broken.unlink()


def test_native_crc_is_checked(tmp_path):
    data = bytearray(FIXTURE.read_bytes())
    data[-1] ^= 128
    broken = tmp_path / "broken.fit"
    broken.write_bytes(data)
    with pytest.raises(ExportError):
        decode_fit(broken)


def test_middle_of_run_automatic_match(session):
    matches = matching_runs(
        [session],
        capture_at(EPOCH_MS + 6000),
        2500,
        "  hugo   A ",
        "Camera A",
        lambda *_: CameraCalibration(),
    )
    assert len(matches) == 1
    assert matches[0].interval_id == "run-001"
    assert matches[0].offset_ms == -1000
    assert matches[0].alignment_source == "automatic"


def test_a_named_skier_never_matches_someone_elses_watch(session):
    assert not matching_runs(
        [session],
        capture_at(EPOCH_MS + 6000),
        1000,
        "Erik",
        "Default camera",
        lambda *_: CameraCalibration(),
    )


def test_a_clip_without_a_skier_matches_by_recording_time(session):
    matches = matching_runs(
        [session, replace(session, session_id="erik-watch", owner="Erik")],
        capture_at(EPOCH_MS + 6000),
        1000,
        "",
        "Default camera",
        lambda *_: CameraCalibration(),
    )
    assert {m.session_id for m in matches} == {session.session_id, "erik-watch"}


def test_multiple_matching_runs_are_returned_not_silently_chosen(session):
    matches = matching_runs(
        [session, replace(session, session_id="another-watch")],
        capture_at(EPOCH_MS + 6000),
        1000,
        "Hugo A",
        "Camera A",
        lambda *_: CameraCalibration(),
    )
    assert len(matches) == 2


def test_camera_correction_and_session_scope(session):
    calls = []

    def calibration(session_id, camera_id):
        calls.append((session_id, camera_id))
        return CameraCalibration(correction_ms=250)

    match = matching_runs(
        [session],
        capture_at(EPOCH_MS + 6000),
        1000,
        "Hugo A",
        "Camera B",
        calibration,
    )[0]
    assert match.offset_ms == -1250
    assert match.camera_correction_ms == 250
    assert calls == [(session.session_id, "Camera B")]


def test_inspection_is_not_automatically_matched(session):
    assert not matching_runs(
        [session],
        capture_at(EPOCH_MS),
        1000,
        "Hugo A",
        "Camera A",
        lambda *_: CameraCalibration(),
    )


def test_clip_can_start_before_the_run(session):
    match = matching_runs(
        [session],
        capture_at(EPOCH_MS + 4000),
        2000,
        "Hugo A",
        "Default camera",
        lambda *_: CameraCalibration(),
    )[0]
    assert match.offset_ms == 1000


def test_capture_priority_and_missing_time():
    capture = CaptureMetadata.from_tags(
        {
            "creation_time": "2026-01-01T00:00:00Z",
            "com.apple.quicktime.creationdate": "2026-07-01T12:00:00+02:00",
        },
        {"creation_time": "2025-01-01T00:00:00Z"},
    )
    assert capture.source == "QuickTime recording date"
    assert capture.utc_ms("UTC") == round(datetime(2026, 7, 1, 10, tzinfo=UTC).timestamp() * 1000)
    with pytest.raises(CaptureTimeError, match="No recording timestamp"):
        CaptureMetadata.from_tags({"encoder": "ffmpeg"}, {}).utc_ms("UTC")


def test_timezone_less_capture_uses_selected_camera_timezone():
    capture = CaptureMetadata("2026-07-01T12:00:00")
    assert capture.utc_ms("UTC") - capture.utc_ms("Europe/Stockholm") == 7200000
    with pytest.raises(CaptureTimeError, match="Unknown camera timezone"):
        capture.utc_ms("invalid/zone")


def test_repeated_dst_time_requires_explicit_choice():
    capture = CaptureMetadata("2026-10-25T02:30:00")
    with pytest.raises(AmbiguousCaptureTime):
        capture.utc_ms("Europe/Stockholm")
    assert capture.utc_ms("Europe/Stockholm", 1) - capture.utc_ms("Europe/Stockholm", 0) == 3600000


def test_nonexistent_dst_time_is_rejected():
    with pytest.raises(CaptureTimeError, match="clock change"):
        CaptureMetadata("2026-03-29T02:30:00").utc_ms("Europe/Stockholm")


def test_source_without_metadata_does_not_use_filesystem_dates(cfr_video):
    capture = probe(cfr_video).capture
    assert capture is not None
    assert capture.timestamp is None


def test_gaps_missing_sensors_and_run_boundaries(session):
    track = GarminTrack(session, "run-001")
    assert track.at(EPOCH_MS + 6000).heart_rate_bpm == 146
    assert track.at(EPOCH_MS + 7000).heart_rate_bpm is None
    assert not track.at(EPOCH_MS + 7000).has_position
    assert track.at(EPOCH_MS + 8000) is None
    assert track.at(EPOCH_MS + 4999) is None
    assert track.at(EPOCH_MS + 9501) is None
    assert track.at_video(0, -1000).timestamp_ms == EPOCH_MS + 6000


def test_vfr_mapping_uses_real_pts(session, vfr_video):
    info = probe(vfr_video)
    track = GarminTrack(session, "run-001")
    for i in (0, 3, 6, 30):
        video_ms = round(info.time_of(i) * 1000)
        sample = track.at_video(video_ms, -1000)
        if sample is not None:
            assert abs(sample.timestamp_ms - (EPOCH_MS + 6000 + video_ms)) <= 750


def test_library_copies_original_and_deduplicates(tmp_path):
    library = SessionLibrary(tmp_path)
    imported = library.import_fit(FIXTURE, "Hugo A")
    again = library.import_fit(FIXTURE, "Another name")
    assert again.owner == "Hugo A"
    assert len(library.sessions()[0]) == 1
    assert (
        library.root / imported.source_sha256 / "original.fit"
    ).read_bytes() == FIXTURE.read_bytes()
    assert len(library.load(imported.source_sha256).samples) == 13
    assert not library.load(imported.source_sha256, samples=False).samples


def test_library_rejects_conflicting_session_identity(tmp_path):
    library = SessionLibrary(tmp_path)
    imported = library.import_fit(FIXTURE, "Hugo A")
    metadata_path = library.root / imported.source_sha256 / "session.json"
    metadata = json.loads(metadata_path.read_text())
    # Independent source with the same session ID.
    other_digest = "1" * 64
    other = library.root / other_digest
    shutil.copytree(metadata_path.parent, other)
    metadata["source_sha256"] = other_digest
    (other / "session.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different original FIT"):
        library.import_fit(FIXTURE, "Hugo A")


def test_cancelled_or_invalid_import_creates_no_entry(tmp_path):
    library = SessionLibrary(tmp_path)
    with pytest.raises(ImportCancelled):
        library.import_fit(FIXTURE, "Hugo A", cancelled=lambda: True)
    assert not library.root.exists()
    with pytest.raises(ValueError, match="name"):
        library.import_fit(FIXTURE, " ")
    assert not library.root.exists()


def test_camera_profiles_are_scoped_and_owner_is_editable(tmp_path):
    library = SessionLibrary(tmp_path)
    imported = library.import_fit(FIXTURE, "Hugo A")
    library.set_calibration(imported.session_id, "Camera A", CameraCalibration("UTC", 1250))
    assert library.calibration(imported.session_id, "Camera A").correction_ms == 1250
    assert library.calibration(imported.session_id, "Camera B").correction_ms == 0
    assert library.calibration("another-day", "Camera A").correction_ms == 0
    library.set_owner(imported.source_sha256, "Erik")
    assert library.load(imported.source_sha256).owner == "Erik"


def test_folder_relocation_keeps_the_session_usable(tmp_path):
    original, moved = tmp_path / "original", tmp_path / "moved"
    original.mkdir()
    session = SessionLibrary(original).import_fit(FIXTURE, "Hugo A")
    shutil.copytree(original, moved)
    assert SessionLibrary(moved).load(session.source_sha256).session_id == session.session_id


def test_checksum_path_cannot_escape_library(tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        SessionLibrary(tmp_path).load("../private")


def test_corrupt_entry_does_not_hide_other_sessions(tmp_path):
    library = SessionLibrary(tmp_path)
    imported = library.import_fit(FIXTURE, "Hugo A")
    bad = library.root / ("b" * 64)
    bad.mkdir()
    (bad / "session.json").write_text("{broken")
    sessions, errors = library.sessions()
    assert len(sessions) == len(errors) == 1
    assert sessions[0].session_id == imported.session_id


def test_garmin_only_sidecar_is_saved_and_old_formats_still_load(tmp_path, session):
    video = tmp_path / "Hugo A.mp4"
    binding = GarminBinding(session.session_id, session.source_sha256, "run-001", -1000)
    data = load_clip_data(video)
    data.garmin = binding
    save_clip_data(video, data)
    assert sidecar_path(video).exists()
    assert load_clip_data(video).garmin == binding
    assert json.loads(data.to_json())["version"] == 3
    for version in (1, 2):
        old = ClipData.from_json(json.dumps({"version": version, "run": {"athlete": "Erik"}}))
        assert old.garmin is None and old.run.athlete == "Erik"


def test_bad_garmin_link_keeps_existing_run_and_markers():
    data = ClipData.from_json(
        json.dumps(
            {
                "version": 3,
                "run": {"athlete": "Hugo A"},
                "garmin": {"source_sha256": "../../unsafe"},
                "markers": [{"kind": "gate", "frame": 4, "time": 0.1, "gate": 3}],
            }
        )
    )
    assert data.garmin is None
    assert data.run.athlete == "Hugo A"
    assert len(data.markers) == 1


@pytest.mark.parametrize("other_digest", ["1" * 64, "f" * 64])
def test_conflicting_identity_rejected_in_any_directory_order(tmp_path, other_digest):
    library = SessionLibrary(tmp_path)
    imported = library.import_fit(FIXTURE, "Hugo A")
    other = library.root / other_digest
    shutil.copytree(library.root / imported.source_sha256, other)
    metadata = json.loads((other / "session.json").read_text())
    metadata["source_sha256"] = other_digest
    (other / "session.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different original FIT"):
        library.import_fit(FIXTURE, "Hugo A")


def test_reimport_repairs_damaged_samples_and_preserves_owner(tmp_path):
    library = SessionLibrary(tmp_path)
    imported = library.import_fit(FIXTURE, "Erik")
    (library.root / imported.source_sha256 / "samples.csv").write_text("not,samples\n1,2\n")
    repaired = library.import_fit(FIXTURE, "Hugo A")
    assert repaired.owner == "Erik"
    assert len(library.load(repaired.source_sha256).samples) == 13
    assert list(library.root.glob(".damaged-*"))


def test_cancel_after_decoding_does_not_commit_a_partial_import(tmp_path):
    library = SessionLibrary(tmp_path)
    calls = []

    def cancelled():
        calls.append(True)
        return len(calls) > 1

    with pytest.raises(ImportCancelled):
        library.import_fit(FIXTURE, "Hugo A", cancelled=cancelled)
    assert library.sessions()[0] == []
    assert not list(library.root.glob(".import-*"))


def test_zero_application_id_sideload_and_schema_validation():
    from garmin_fit_sdk import Decoder, Stream

    from skianalys.core.garmin.fit import normalize_messages

    with FIXTURE.open("rb") as file:
        messages, errors = Decoder(Stream.from_buffered_reader(file)).read(
            convert_datetimes_to_dates=False,
        )
    assert not errors
    messages["developer_data_id_mesgs"][0]["application_id"] = [0] * 16
    metadata, rows = normalize_messages(messages)
    assert metadata["source_app_id"] == "0" * 32 and len(rows) == 13
    key = next(
        d["key"] for d in messages["field_description_mesgs"] if d.get("field_name") == "ski_schema"
    )
    messages["session_mesgs"][0]["developer_fields"][key] = 2
    with pytest.raises(ExportError, match="Unsupported schema"):
        normalize_messages(messages)


def test_date_only_metadata_is_not_an_automatic_recording_time():
    with pytest.raises(CaptureTimeError, match="time"):
        CaptureMetadata("2026-10-25").utc_ms("UTC")
