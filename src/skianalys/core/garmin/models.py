"""Typed schema-1 recordings and the per-clip synchronization binding."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any


def integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {label}")
    if not math.isfinite(value) or int(value) != value:
        raise ValueError(f"Invalid {label}")
    return int(value)


@dataclass(frozen=True)
class GarminInterval:
    interval_id: str
    kind: str
    run_id: int | None
    status: str
    start_utc_ms: int
    end_utc_ms: int
    incomplete_reason: str | None = None

    @property
    def duration_ms(self) -> int:
        return self.end_utc_ms - self.start_utc_ms

    @property
    def label(self) -> str:
        name = "Inspection" if self.kind == "inspection" else f"Run {self.run_id}"
        reason = f" ({self.incomplete_reason})" if self.incomplete_reason else ""
        return f"{name} · {self.status}{reason} · {self.duration_ms / 1000:.1f} s"

    @classmethod
    def from_dict(cls, data: dict) -> GarminInterval:
        start = integer(data["start_utc_ms"], "interval start")
        end = integer(data["end_utc_ms"], "interval end")
        kind, status = data["kind"], data["status"]
        if (
            end < start
            or kind not in ("inspection", "run")
            or status not in ("complete", "incomplete")
        ):
            raise ValueError("Invalid Garmin interval")
        return cls(
            str(data["interval_id"]),
            kind,
            data.get("run_id"),
            status,
            start,
            end,
            data.get("incomplete_reason"),
        )


@dataclass(frozen=True)
class GarminSample:
    timestamp_ms: int
    interval_id: str | None
    speed_mps: float | None
    heart_rate_bpm: float | None
    latitude_deg: float | None
    longitude_deg: float | None
    elevation_m: float | None
    gps_quality: int | None

    @property
    def has_position(self) -> bool:
        return (
            self.latitude_deg is not None
            and self.longitude_deg is not None
            and self.gps_quality in (3, 4)
            and -90 <= self.latitude_deg <= 90
            and -180 <= self.longitude_deg <= 180
        )

    @classmethod
    def from_row(cls, row: dict) -> GarminSample:
        def number(name):
            raw = row.get(name)
            if raw is None or raw == "":
                return None
            value = float(raw)
            return value if math.isfinite(value) else None

        timestamp = float(row["timestamp_utc_ms"])
        return cls(
            integer(timestamp, "sample timestamp"),
            row.get("interval_id") or None,
            number("speed_mps"),
            number("heart_rate_bpm"),
            number("latitude_deg"),
            number("longitude_deg"),
            number("elevation_m"),
            int(number("gps_quality")) if number("gps_quality") is not None else None,
        )


@dataclass(frozen=True)
class GarminSession:
    session_id: str
    source_sha256: str
    owner: str
    start_utc_ms: int
    intervals: tuple[GarminInterval, ...]
    metadata: dict
    samples: tuple[GarminSample, ...] = ()

    @classmethod
    def from_normalized(cls, metadata: dict, owner: str, rows=()) -> GarminSession:
        if metadata.get("schema_version") != 1:
            raise ValueError("Unsupported Garmin session schema")
        digest = str(metadata.get("source_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Missing or invalid original FIT checksum")
        session_id = metadata.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("Missing Garmin session ID")
        inspection = metadata.get("inspection")
        intervals = ([inspection] if inspection is not None else []) + metadata.get("runs", [])
        return cls(
            session_id,
            digest,
            owner,
            integer(metadata["session_start_utc_ms"], "session time"),
            tuple(GarminInterval.from_dict(item) for item in intervals),
            metadata,
            tuple(
                sorted(
                    (GarminSample.from_row(row) for row in rows),
                    key=lambda sample: sample.timestamp_ms,
                )
            ),
        )

    def interval(self, interval_id: str) -> GarminInterval | None:
        return next((item for item in self.intervals if item.interval_id == interval_id), None)


@dataclass(frozen=True)
class GarminBinding:
    session_id: str
    source_sha256: str
    interval_id: str
    offset_ms: int = 0
    camera_id: str = "Default camera"
    alignment_source: str = "unverified"
    camera_correction_ms: int = 0
    capture_fold: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> GarminBinding:
        digest = data["source_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid Garmin source checksum")
        source = data.get("alignment_source", "unverified")
        if source not in ("automatic", "manual", "unverified"):
            raise ValueError("Invalid Garmin alignment source")
        fold = data.get("capture_fold")
        if fold not in (None, 0, 1):
            raise ValueError("Invalid daylight-saving choice")
        for key in ("session_id", "interval_id"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"Invalid Garmin {key}")
        return cls(
            data["session_id"],
            digest,
            data["interval_id"],
            integer(data.get("offset_ms", 0), "sync offset"),
            str(data.get("camera_id") or "Default camera"),
            source,
            integer(data.get("camera_correction_ms", 0), "camera correction"),
            fold,
        )


@dataclass(frozen=True)
class CameraCalibration:
    timezone: str = "Europe/Stockholm"
    correction_ms: int = 0
