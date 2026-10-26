"""Schema-1 FIT decoder adapted from the companion Garmin Alpine Training app.

Authoritative app intervals override native lap timing. This module is standalone;
installed builds do not depend on the watch project folder.
"""

from __future__ import annotations

import bisect
import hashlib
import math
from datetime import UTC, datetime
from pathlib import Path

APP_ID = bytes.fromhex("5d3b8167a50d4be29c8ea492ddc07970")
FIT_EPOCH_S = 631065600
SCHEMA_VERSION = 1
REASONS = {
    0: None,
    1: "off_course",
    2: "ascent",
    3: "inactivity",
    4: "gps_loss",
    5: "session_ended",
}
CSV_FIELDS = [
    "timestamp_utc_ms",
    "relative_time_ms",
    "interval_id",
    "run_id",
    "speed_mps",
    "heart_rate_bpm",
    "latitude_deg",
    "longitude_deg",
    "elevation_m",
    "gps_quality",
]


class ExportError(ValueError):
    """A damaged, incompatible, or non-Alpine-Training recording."""


def _number(value):
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _application_id(value):
    if isinstance(value, str):
        try:
            return bytes.fromhex(value.replace("-", ""))
        except ValueError:
            return None
    try:
        return bytes(value) if value is not None else None
    except (TypeError, ValueError):
        return None


# (wire field ID, FIT base type without endian flag, native message number).
FIELD_CONTRACT = {
    "ski_schema": (0, 4, 18),
    "ski_session_id": (1, 7, 18),
    "ski_epoch_s": (2, 9, 18),
    "ski_start_lat": (3, 9, 18),
    "ski_start_lon": (4, 9, 18),
    "ski_finish_lat": (5, 9, 18),
    "ski_finish_lon": (6, 9, 18),
    "ski_course_ready": (7, 2, 18),
    "ski_phase": (10, 2, 20),
    "ski_attempt": (11, 4, 20),
    "ski_gps": (12, 2, 20),
    "ski_kind": (20, 2, 19),
    "ski_run_id": (21, 4, 19),
    "ski_begin_ms": (22, 6, 19),
    "ski_end_ms": (23, 6, 19),
    "ski_complete": (24, 2, 19),
    "ski_reason": (25, 2, 19),
}


def _field_map(messages):
    identities = messages.get("developer_data_id_mesgs", [])
    descriptions = messages.get("field_description_mesgs", [])
    indices = {
        m["developer_data_index"]
        for m in identities
        if _application_id(m.get("application_id")) == APP_ID
    }
    # Garmin's simulator/sideload recorder can emit a zero application ID.
    # Accept that form only when the entire on-wire schema matches.
    if not indices:
        for identity in identities:
            if _application_id(identity.get("application_id")) != bytes(16):
                continue
            candidate = identity["developer_data_index"]
            contract = {}
            for d in descriptions:
                if d.get("developer_data_index") != candidate:
                    continue
                name = d.get("name", d.get("field_name"))
                base_type = _number(d.get("fit_base_type_id"))
                if base_type is not None:
                    contract[name] = (
                        d.get("field_definition_number"),
                        int(base_type) & 31,
                        d.get("native_mesg_num"),
                    )
            if all(contract.get(name) == spec for name, spec in FIELD_CONTRACT.items()):
                indices.add(candidate)
    if not indices:
        raise ExportError(
            "This file has no valid Alpine Training identity/schema. Copy the original FIT file."
        )
    result = {}
    for description in descriptions:
        if description.get("developer_data_index") in indices:
            name = description.get("name", description.get("field_name"))
            if isinstance(name, str) and name.startswith("ski_"):
                result[description["key"]] = name
    return result


def _flatten(message, fields):
    result = dict(message)
    for key, value in message.get("developer_fields", {}).items():
        if key in fields:
            if isinstance(value, (list, tuple)) and len(value) == 1:
                value = value[0]
            result[fields[key]] = value
    return result


def _required_number(message, key, integer=False):
    value = _number(message.get(key))
    if value is None or (integer and value != int(value)):
        raise ExportError(f"Missing or invalid required field: {key}")
    return int(value) if integer else value


def _timestamp_ms(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return round(value.timestamp() * 1000)
    value = _number(value)
    if value is None:
        raise ExportError("A sample has no valid FIT timestamp.")
    return round((value + FIT_EPOCH_S) * 1000)


def _coordinate(value, latitude):
    value = _number(value)
    if value is None:
        return None
    degrees = value * 180.0 / (2**31)
    limit = 90 if latitude else 180
    return degrees if -limit <= degrees <= limit else None


def _marker(session, prefix):
    lat = _number(session.get(f"ski_{prefix}_lat"))
    lon = _number(session.get(f"ski_{prefix}_lon"))
    if lat is None or lon is None:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ExportError(f"Invalid {prefix} course marker.")
    return {"latitude_deg": lat, "longitude_deg": lon}


def _intervals(messages, fields, epoch_ms):
    found = {}
    identities = {}
    for raw in messages.get("lap_mesgs", []):
        message = _flatten(raw, fields)
        kind = _number(message.get("ski_kind"))
        if kind not in (1, 2):
            continue
        run_id = _required_number(message, "ski_run_id", integer=True)
        begin = _required_number(message, "ski_begin_ms", integer=True)
        end = _required_number(message, "ski_end_ms", integer=True)
        complete = _required_number(message, "ski_complete", integer=True)
        reason = _required_number(message, "ski_reason", integer=True)
        if run_id < 0 or (kind == 1 and run_id != 0) or (kind == 2 and run_id == 0):
            raise ExportError("Invalid inspection/run identifier.")
        if begin < 0 or end < begin or complete not in (0, 1):
            raise ExportError("Invalid run boundaries or completion flag.")
        if (complete == 1 and reason != 0) or (complete == 0 and reason == 0):
            raise ExportError("Run completion and reason disagree.")
        key = (int(kind), run_id, begin, end, complete, reason)
        identity = (int(kind), run_id)
        if identity in identities and identities[identity] != key:
            raise ExportError("Conflicting metadata for the same inspection/run.")
        identities[identity] = key
        # Native/implicit laps may repeat the most recent developer values.
        found[key] = {
            "interval_id": "inspection" if kind == 1 else f"run-{run_id:03d}",
            "kind": "inspection" if kind == 1 else "run",
            "run_id": None if kind == 1 else run_id,
            "status": "complete" if complete else "incomplete",
            "incomplete_reason": REASONS.get(reason, f"unknown:{reason}"),
            "start_utc_ms": epoch_ms + begin,
            "end_utc_ms": epoch_ms + end,
            "duration_ms": end - begin,
        }
    intervals = sorted(found.values(), key=lambda item: item["start_utc_ms"])
    for left, right in zip(intervals, intervals[1:], strict=False):
        if left["end_utc_ms"] > right["start_utc_ms"]:
            raise ExportError("Overlapping app intervals; refusing an ambiguous export.")
    if sum(item["kind"] == "inspection" for item in intervals) > 1:
        raise ExportError("Multiple inspections are not supported by schema 1.")
    runs = [item for item in intervals if item["kind"] == "run"]
    if runs and not any(
        item["kind"] == "inspection" and item["status"] == "complete" for item in intervals
    ):
        raise ExportError("Run metadata is present without a completed inspection.")
    if [item["run_id"] for item in runs] != list(range(1, len(runs) + 1)):
        raise ExportError("Missing or unordered attempt metadata; use the original FIT.")
    return intervals


def _rows(messages, fields, intervals):
    starts = [item["start_utc_ms"] for item in intervals]
    rows = []
    for raw in messages.get("record_mesgs", []):
        record = _flatten(raw, fields)
        timestamp = _timestamp_ms(record.get("timestamp"))
        speed = _number(record.get("enhanced_speed"))
        if speed is None:
            speed = _number(record.get("speed"))
        if speed is not None and speed < 0:
            speed = None
        elevation = _number(record.get("enhanced_altitude"))
        if elevation is None:
            elevation = _number(record.get("altitude"))
        heart_rate = _number(record.get("heart_rate"))
        if heart_rate is not None and heart_rate <= 0:
            heart_rate = None
        quality = _number(record.get("ski_gps"))
        row = dict.fromkeys(CSV_FIELDS)
        row.update(
            timestamp_utc_ms=timestamp,
            speed_mps=speed,
            heart_rate_bpm=heart_rate,
            latitude_deg=_coordinate(record.get("position_lat"), True),
            longitude_deg=_coordinate(record.get("position_long"), False),
            elevation_m=elevation,
            gps_quality=quality,
        )
        index = bisect.bisect_right(starts, timestamp) - 1
        if index >= 0 and timestamp <= intervals[index]["end_utc_ms"]:
            interval = intervals[index]
            row.update(
                relative_time_ms=timestamp - interval["start_utc_ms"],
                interval_id=interval["interval_id"],
                run_id=interval["run_id"],
            )
        rows.append(row)
    rows.sort(key=lambda item: item["timestamp_utc_ms"])
    return rows


def _quality(interval, rows):
    selected = [row for row in rows if row["interval_id"] == interval["interval_id"]]
    gaps = [
        {
            "after_utc_ms": a["timestamp_utc_ms"],
            "duration_ms": b["timestamp_utc_ms"] - a["timestamp_utc_ms"],
        }
        for a, b in zip(selected, selected[1:], strict=False)
        if b["timestamp_utc_ms"] - a["timestamp_utc_ms"] > 1500
    ]
    interval["data_quality"] = {
        "sample_count": len(selected),
        "missing_heart_rate_samples": sum(r["heart_rate_bpm"] is None for r in selected),
        "missing_position_samples": sum(
            r["latitude_deg"] is None or r["longitude_deg"] is None for r in selected
        ),
        "poor_or_missing_gps_samples": sum(r["gps_quality"] not in (3, 4) for r in selected),
        "sample_gaps": gaps,
    }


def normalize_messages(messages, *, source_name=None, source_sha256=None):
    """Normalize decoded schema-1 FIT messages without writing files."""
    fields = _field_map(messages)
    sessions = [_flatten(raw, fields) for raw in messages.get("session_mesgs", [])]
    sessions = [session for session in sessions if session.get("ski_schema") is not None]
    if len(sessions) != 1:
        raise ExportError("Expected exactly one saved Alpine Training session.")
    session = sessions[0]
    version = _required_number(session, "ski_schema", integer=True)
    if version != SCHEMA_VERSION:
        raise ExportError(f"Unsupported schema version {version}; supported: {SCHEMA_VERSION}.")
    session_id = session.get("ski_session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ExportError("Missing stable session identifier.")
    epoch_ms = round(_required_number(session, "ski_epoch_s") * 1000)
    intervals = _intervals(messages, fields, epoch_ms)
    rows = _rows(messages, fields, intervals)
    for interval in intervals:
        _quality(interval, rows)
    inspection = next((item for item in intervals if item["kind"] == "inspection"), None)
    course_ready = _required_number(session, "ski_course_ready", integer=True)
    if course_ready not in (0, 1):
        raise ExportError("Invalid course-ready flag.")
    start = _marker(session, "start")
    finish = _marker(session, "finish") if course_ready else None
    if course_ready and (
        start is None or finish is None or inspection is None or inspection["status"] != "complete"
    ):
        raise ExportError("Completed course metadata is missing its markers or inspection.")
    polyline = []
    if inspection:
        polyline = [
            [row["latitude_deg"], row["longitude_deg"]]
            for row in rows
            if row["interval_id"] == "inspection"
            and row["latitude_deg"] is not None
            and row["longitude_deg"] is not None
            and row["gps_quality"] in (3, 4)
        ]
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "session_start_utc_ms": epoch_ms,
        "source_file": source_name,
        "source_sha256": source_sha256,
        "source_app_id": APP_ID.hex()
        if any(
            _application_id(m.get("application_id")) == APP_ID
            for m in messages.get("developer_data_id_mesgs", [])
        )
        else bytes(16).hex(),
        "samples_file": "samples.csv",
        "course": {
            "ready": bool(course_ready),
            "start": start,
            "finish": finish,
            "inspection_polyline_lat_lon": polyline,
        },
        "inspection": inspection,
        "runs": [item for item in intervals if item["kind"] == "run"],
        "timing": {
            "sample_times": "original",
            "boundaries": "GPS estimates",
            "video_alignment": "video_time_ms = relative_time_ms + offset_ms",
        },
    }
    return metadata, rows


def decode_fit(source):
    """Validate and decode an original FIT using Garmin's official SDK."""
    try:
        from garmin_fit_sdk import Decoder, Stream
    except ImportError as error:
        raise ExportError(
            "The Garmin FIT SDK is missing. Reinstall the app dependencies."
        ) from error
    source = Path(source)
    payload = source.read_bytes()
    stream = Stream.from_byte_array(bytearray(payload))
    try:
        messages, errors = Decoder(stream).read(convert_datetimes_to_dates=False)
    finally:
        stream.close()
    if errors:
        raise ExportError("FIT decoding failed: " + "; ".join(map(str, errors)))
    digest = hashlib.sha256(payload).hexdigest()
    return normalize_messages(messages, source_name=source.name, source_sha256=digest)
