"""Portable per-video-folder session library; original FITs are copied, never moved."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from .fit import CSV_FIELDS, decode_fit
from .models import CameraCalibration, GarminSession, integer


class ImportCancelled(Exception):
    pass


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class SessionLibrary:
    def __init__(self, video_folder: str | Path):
        self.root = Path(video_folder) / ".skianalys" / "garmin"

    def _entry(self, checksum: str) -> Path:
        if len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum):
            raise ValueError("Invalid Garmin session checksum")
        return self.root / checksum

    def sessions(self) -> tuple[list[GarminSession], list[str]]:
        sessions, errors = [], []
        if not self.root.exists():
            return sessions, errors
        for path in sorted(self.root.glob("*/session.json")):
            if path.parent.name.startswith("."):
                continue
            try:
                sessions.append(self.load(path.parent.name, samples=False))
            except (OSError, ValueError, TypeError, KeyError) as error:
                errors.append(f"{path.parent.name[:8]}: {error}")
        return sorted(sessions, key=lambda item: item.start_utc_ms), errors

    def load(self, checksum: str, *, samples: bool = True) -> GarminSession:
        entry = self._entry(checksum)
        metadata = json.loads((entry / "session.json").read_text(encoding="utf-8"))
        owner = json.loads((entry / "owner.json").read_text(encoding="utf-8"))["skier"]
        rows = []
        if samples:
            with (entry / "samples.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        result = GarminSession.from_normalized(metadata, str(owner), rows)
        if result.source_sha256 != checksum:
            raise ValueError("Stored Garmin checksum does not match its folder")
        return result

    def import_fit(self, source: str | Path, owner: str, cancelled=lambda: False) -> GarminSession:
        source = Path(source)
        if not owner.strip():
            raise ValueError("Set the watch wearer's name before importing.")
        if cancelled():
            raise ImportCancelled()
        metadata, rows = decode_fit(source)
        session = GarminSession.from_normalized(metadata, owner.strip(), rows)
        existing, _errors = self.sessions()
        same_id = [other for other in existing if other.session_id == session.session_id]
        if any(other.source_sha256 != session.source_sha256 for other in same_id):
            raise ValueError("This session ID already exists with a different original FIT.")
        if same_id:
            try:
                return self.load(session.source_sha256)
            except (OSError, ValueError, KeyError, TypeError):
                session = replace(session, owner=same_id[0].owner)
        target = self._entry(session.source_sha256)
        self.root.mkdir(parents=True, exist_ok=True)
        staging = self.root / f".import-{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            shutil.copyfile(source, staging / "original.fit")
            if hashlib.sha256((staging / "original.fit").read_bytes()).hexdigest() != (
                session.source_sha256
            ):
                raise ValueError("The original FIT changed while importing; try again.")
            (staging / "session.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            (staging / "owner.json").write_text(
                json.dumps({"skier": session.owner}, ensure_ascii=False),
                encoding="utf-8",
            )
            with (staging / "samples.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            if cancelled():
                raise ImportCancelled()
            damaged = None
            if target.exists():
                # Explicit reimport repairs the same original FIT while preserving the
                # damaged files for recovery. Different originals never overwrite.
                damaged = self.root / f".damaged-{uuid.uuid4().hex}"
                os.rename(target, damaged)
            try:
                os.rename(staging, target)
            except OSError:
                if damaged is not None and not target.exists():
                    os.rename(damaged, target)
                raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return session

    def set_owner(self, checksum: str, owner: str) -> None:
        if not owner.strip():
            raise ValueError("A skier name is required.")
        entry = self._entry(checksum)
        if not (entry / "session.json").is_file():
            raise ValueError("The Garmin session is missing.")
        atomic_json(entry / "owner.json", {"skier": owner.strip()})

    def _cameras(self) -> dict:
        path = self.root / "cameras.json"
        if not path.exists():
            return {"version": 1, "sessions": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != 1 or not isinstance(data.get("sessions"), dict):
            raise ValueError("Unsupported camera settings format")
        return data

    def camera_names(self, session_id: str) -> list[str]:
        return sorted(self._cameras()["sessions"].get(session_id, {}))

    def calibration(self, session_id: str, camera_id: str) -> CameraCalibration:
        raw = self._cameras()["sessions"].get(session_id, {}).get(camera_id, {})
        return CameraCalibration(
            str(raw.get("timezone", "Europe/Stockholm")),
            integer(raw.get("correction_ms", 0), "camera correction"),
        )

    def set_calibration(
        self,
        session_id: str,
        camera_id: str,
        calibration: CameraCalibration,
    ) -> None:
        from zoneinfo import ZoneInfo

        ZoneInfo(calibration.timezone)  # validate before touching existing settings
        data = self._cameras()
        data["sessions"].setdefault(session_id, {})[camera_id] = asdict(calibration)
        atomic_json(self.root / "cameras.json", data)
