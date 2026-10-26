"""Import FIT files off the UI thread, with no partial library entry on cancellation."""

from __future__ import annotations

from threading import Event

from PySide6.QtCore import QThread, Signal

from skianalys.core.garmin.library import ImportCancelled, SessionLibrary


class GarminImportJob(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, folder, source, owner, parent=None):
        super().__init__(parent)
        self.folder, self.source, self.owner = folder, source, owner
        self._cancel = Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            session = SessionLibrary(self.folder).import_fit(
                self.source,
                self.owner,
                self._cancel.is_set,
            )
            self.succeeded.emit(session)
        except ImportCancelled:
            self.failed.emit("Import cancelled.")
        except Exception as error:
            self.failed.emit(str(error))
