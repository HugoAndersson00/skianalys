"""One open clip's stored data: undo history, autosave, and undoable marker edits."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from skianalys.core.clipdata import load_clip_data, save_clip_data, sidecar_path
from skianalys.core.garmin.models import GarminBinding
from skianalys.core.markers import Marker, next_gate_number, renumbered_gates
from skianalys.core.runinfo import RunInfo
from skianalys.core.video import ClipInfo

log = logging.getLogger(__name__)

SAVE_DELAY_MS = 400


class ReplaceMarker(QUndoCommand):
    """Add (before=None), delete (after=None) or edit a marker, using dict snapshots."""

    def __init__(self, doc: ClipDocument, marker_id: str, before, after, text: str = ""):
        super().__init__(text)
        self.doc, self.marker_id, self.before, self.after = doc, marker_id, before, after

    def redo(self) -> None:
        self.doc._apply_marker(self.marker_id, self.after)

    def undo(self) -> None:
        self.doc._apply_marker(self.marker_id, self.before)


class SetRunInfo(QUndoCommand):
    def __init__(self, doc: ClipDocument, before: RunInfo, after: RunInfo):
        super().__init__("Edit run details")
        self.doc, self.before, self.after = doc, before, after

    def redo(self) -> None:
        self.doc._apply_run(self.after)

    def undo(self) -> None:
        self.doc._apply_run(self.before)


class ClipDocument(QObject):
    """Owns ``data`` for one clip. Every change goes through ``undo_stack`` and is saved
    to the sidecar file shortly afterwards (see ``changed``)."""

    garmin_changed = Signal()
    markers_changed = Signal()
    run_changed = Signal()
    save_failed = Signal(str)

    def __init__(self, video_path: str | Path, info: ClipInfo, parent=None) -> None:
        super().__init__(parent)
        self.video_path = Path(video_path)
        self.info = info
        self.undo_stack = QUndoStack(self)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self.save)

        self.load_error: str | None = None
        try:
            self.data = load_clip_data(self.video_path)
        except Exception as exc:  # corrupt or unreadable: keep a copy, start empty
            sidecar = sidecar_path(self.video_path)
            backup = _free_backup_path(sidecar)
            sidecar.replace(backup)
            self.data = load_clip_data(self.video_path)
            self.load_error = f"Could not read saved data ({exc}); moved to {backup.name}"
            log.warning(self.load_error)

    # --- persistence ---------------------------------------------------------------------

    def changed(self) -> None:
        """Call after any change to ``data``: schedules a save."""
        self._save_timer.start()

    def save(self) -> None:
        try:
            save_clip_data(self.video_path, self.data)
        except OSError as exc:
            log.exception("Saving clip data failed")
            self.save_failed.emit(f"Could not save: {exc}")

    def close(self) -> None:
        if self._save_timer.isActive():
            self._save_timer.stop()
            self.save()

    def set_garmin(self, binding: GarminBinding | None, merge_token=None) -> None:
        if binding != self.data.garmin:
            self.undo_stack.push(SetGarmin(self, self.data.garmin, binding, merge_token))

    def _apply_garmin(self, binding: GarminBinding | None) -> None:
        self.data.garmin = binding
        self.changed()
        self.garmin_changed.emit()

    # --- markers -------------------------------------------------------------------------

    def markers_at(self, frame: int) -> list[Marker]:
        return [m for m in self.data.markers if m.frame == frame]

    def add_marker(self, kind: str, frame: int, label: str = "") -> Marker | None:
        """Add a marker at ``frame``; gates are numbered automatically. Returns None if
        an identical marker (same kind, or the same gate) is already there."""
        gate = next_gate_number(self.data.markers, frame) if kind == "gate" else None
        if any(m.kind == kind for m in self.markers_at(frame)):
            return None
        marker = Marker(kind, frame, self.info.time_of(frame), gate=gate, label=label)
        title = f"Add {marker.name.lower()}"
        self.undo_stack.push(ReplaceMarker(self, marker.id, None, marker.to_dict(), title))
        return marker

    def delete_marker(self, marker: Marker) -> None:
        text = f"Delete {marker.name.lower()}"
        self.undo_stack.push(ReplaceMarker(self, marker.id, marker.to_dict(), None, text))

    def move_marker(self, marker: Marker, frame: int) -> None:
        frame = min(max(frame, 0), self.info.frame_count - 1)
        if frame == marker.frame:
            return
        after = {**marker.to_dict(), "frame": frame, "time": self.info.time_of(frame)}
        self.undo_stack.push(ReplaceMarker(self, marker.id, marker.to_dict(), after, "Move marker"))

    def rename_marker(self, marker: Marker, label: str) -> None:
        after = {**marker.to_dict(), "label": label}
        self.undo_stack.push(ReplaceMarker(self, marker.id, marker.to_dict(), after, "Rename mark"))

    def renumber_gates(self, marker: Marker, number: int) -> None:
        """Make ``marker`` gate ``number`` and the following gates count on from it."""
        changed = renumbered_gates(self.data.markers, marker, number)
        if not changed:
            return
        self.undo_stack.beginMacro(f"Renumber gates from {number}")
        for new in changed:
            old = self.data.marker(new.id)
            self.undo_stack.push(ReplaceMarker(self, new.id, old.to_dict(), new.to_dict()))
        self.undo_stack.endMacro()

    def _apply_marker(self, marker_id: str, snapshot: dict | None) -> None:
        existing = self.data.marker(marker_id)
        if existing is not None:
            self.data.markers.remove(existing)
        if snapshot is not None:
            self.data.markers.append(Marker.from_dict(snapshot))
        self.data.markers.sort(key=lambda m: (m.frame, m.kind))
        self.changed()
        self.markers_changed.emit()

    # --- run details ---------------------------------------------------------------------

    def set_run(self, run: RunInfo) -> None:
        if run != self.data.run:
            self.undo_stack.push(SetRunInfo(self, self.data.run, run))

    def _apply_run(self, run: RunInfo) -> None:
        self.data.run = run
        self.changed()
        self.run_changed.emit()


def _free_backup_path(path: Path) -> Path:
    candidate = path.with_name(path.name + ".bak")
    n = 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.name}.bak{n}")
    return candidate


class SetGarmin(QUndoCommand):
    """One undo step per adjustment gesture; other edits remain independent."""

    def __init__(self, doc, before, after, merge_token=None):
        super().__init__("Adjust Garmin synchronization")
        self.doc, self.before, self.after = doc, before, after
        self.merge_token = merge_token

    def redo(self):
        self.doc._apply_garmin(self.after)

    def undo(self):
        self.doc._apply_garmin(self.before)

    def id(self):
        return 7701 if self.merge_token is not None else -1

    def mergeWith(self, other):
        if not isinstance(other, SetGarmin):
            return False
        if self.doc is not other.doc or self.merge_token != other.merge_token:
            return False
        self.after = other.after
        return True
