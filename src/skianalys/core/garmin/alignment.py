"""Camera-clock interpretation and PTS-based video/run matching."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .models import GarminBinding, GarminSample, GarminSession

MAX_SAMPLE_GAP_MS = 1500


class CaptureTimeError(ValueError):
    pass


class AmbiguousCaptureTime(CaptureTimeError):
    pass


@dataclass(frozen=True)
class CaptureMetadata:
    timestamp: str | None = None
    source: str = ""
    camera: str = "Default camera"

    @classmethod
    def from_tags(cls, container: dict, stream: dict) -> CaptureMetadata:
        # QuickTime's camera date can retain the original timezone.
        candidates = [
            (container, "com.apple.quicktime.creationdate", "QuickTime recording date"),
            (stream, "com.apple.quicktime.creationdate", "QuickTime recording date"),
            (container, "creation_time", "Container creation time"),
            (stream, "creation_time", "Video stream creation time"),
        ]
        model = container.get("com.apple.quicktime.model", "").strip()
        make = container.get("com.apple.quicktime.make", "").strip()
        camera = " ".join(part for part in (make, model) if part) or "Default camera"
        for tags, key, source in candidates:
            value = tags.get(key)
            if value and value.strip():
                return cls(value.strip(), source, camera)
        return cls(camera=camera)

    def utc_ms(self, timezone_name: str, fold: int | None = None) -> int:
        if not self.timestamp:
            raise CaptureTimeError("No recording timestamp: select a run and match a frame.")
        raw = self.timestamp.strip()
        if not re.search(r"[T ]\d{2}:\d{2}:\d{2}", raw):
            raise CaptureTimeError("Recording metadata has a date but no recording time.")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            try:
                dt = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
            except ValueError as error:
                raise CaptureTimeError(
                    "Recording timestamp is not a supported date/time."
                ) from error
        if dt.tzinfo is not None:
            return round(dt.timestamp() * 1000)
        try:
            zone = ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise CaptureTimeError(f"Unknown camera timezone: {timezone_name}") from error
        choices = {}
        for candidate_fold in (0, 1):
            candidate = dt.replace(tzinfo=zone, fold=candidate_fold)
            utc = candidate.astimezone(UTC)
            if utc.astimezone(zone).replace(tzinfo=None) == dt:
                choices[candidate_fold] = round(utc.timestamp() * 1000)
        if not choices:
            raise CaptureTimeError("Camera time falls in a daylight-saving clock change.")
        if len(set(choices.values())) > 1:
            if fold not in choices:
                raise AmbiguousCaptureTime(
                    "Choose the first or second occurrence of this clock time."
                )
            return choices[fold]
        return next(iter(choices.values()))


def normalized_skier(name: str) -> str:
    return " ".join(name.split()).casefold()


def matching_runs(
    sessions: list[GarminSession],
    capture: CaptureMetadata,
    duration_ms: int,
    athlete: str,
    camera_id: str,
    calibration_for,
    fold: int | None = None,
) -> list[GarminBinding]:
    """Runs that actually overlap the clip in time. A named skier only matches their own
    watch sessions (never a teammate's); a clip with no skier matches any session, and
    the caller links it only when exactly one run overlaps."""
    skier = normalized_skier(athlete)
    matches = []
    for session in sessions:
        if skier and normalized_skier(session.owner) != skier:
            continue
        calibration = calibration_for(session.session_id, camera_id)
        start = capture.utc_ms(calibration.timezone, fold) + calibration.correction_ms
        end = start + duration_ms
        for interval in session.intervals:
            if interval.kind != "run":
                continue
            if min(end, interval.end_utc_ms) > max(start, interval.start_utc_ms):
                matches.append(
                    GarminBinding(
                        session.session_id,
                        session.source_sha256,
                        interval.interval_id,
                        interval.start_utc_ms - start,
                        camera_id,
                        "automatic",
                        calibration.correction_ms,
                        fold,
                    )
                )
    return matches


class GarminTrack:
    """An interval's native samples; never synthesize readings across gaps."""

    def __init__(self, session: GarminSession, interval_id: str):
        self.interval = session.interval(interval_id)
        if self.interval is None:
            raise ValueError("The saved Garmin run is missing from this session.")
        self.samples = tuple(
            item
            for item in session.samples
            if item.interval_id == interval_id
            and self.interval.start_utc_ms <= item.timestamp_ms <= self.interval.end_utc_ms
        )
        self.timestamps = tuple(item.timestamp_ms for item in self.samples)

    def at(self, timestamp_ms: int) -> GarminSample | None:
        if not self.samples or not (
            self.interval.start_utc_ms <= timestamp_ms <= self.interval.end_utc_ms
        ):
            return None
        i = bisect.bisect_left(self.timestamps, timestamp_ms)
        if i < len(self.samples) and self.timestamps[i] == timestamp_ms:
            return self.samples[i]
        if (
            0 < i < len(self.samples)
            and self.timestamps[i] - self.timestamps[i - 1] > MAX_SAMPLE_GAP_MS
        ):
            return None
        choices = [j for j in (i - 1, i) if 0 <= j < len(self.samples)]
        nearest = min(choices, key=lambda j: abs(self.timestamps[j] - timestamp_ms))
        if abs(self.timestamps[nearest] - timestamp_ms) > MAX_SAMPLE_GAP_MS // 2:
            return None
        return self.samples[nearest]

    def video_time_ms(self, sample: GarminSample, offset_ms: int) -> int:
        return sample.timestamp_ms - self.interval.start_utc_ms + offset_ms

    def at_video(self, video_time_ms: int, offset_ms: int) -> GarminSample | None:
        return self.at(self.interval.start_utc_ms + video_time_ms - offset_ms)
