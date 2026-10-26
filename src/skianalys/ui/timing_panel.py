"""Side panel: run details, timing markers with splits, and turn rhythm."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.runinfo import DISCIPLINES, RunInfo
from skianalys.core.timing import split_table, timed_span, turn_summary
from skianalys.ui.document import ClipDocument
from skianalys.ui.theme import is_dark

# (kind, button text, key, what it marks): buttons for the mouse, keys while stepping.
MARKER_BUTTONS = (
    ("start", "Start", "S", "the start"),
    ("gate", "Gate", "G", "a gate (numbered automatically)"),
    ("finish", "Finish", "F", "the finish"),
    ("edge", "Edge", "E", "an edge change (the start of a turn)"),
    ("mark", "Mark", "M", "a moment of your choice"),
)


def seconds(value: float | None, sign: bool = False) -> str:
    if value is None:
        return ""
    return f"{value:+.2f}" if sign else f"{value:.2f}"


class TimingPanel(QWidget):
    seek_requested = Signal(int)
    marker_menu_requested = Signal(str, QPoint)  # marker id, global position
    compare_requested = Signal()
    export_requested = Signal()
    marker_requested = Signal(str)  # a marker kind, for the frame on screen

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document: ClipDocument | None = None

        self.athlete = QLineEdit()
        self.date = QLineEdit()
        self.date.setPlaceholderText("YYYY-MM-DD")
        self.discipline = QComboBox()
        self.discipline.setEditable(True)
        self.discipline.addItems(["", *DISCIPLINES])
        self.place = QLineEdit()
        self.run = QLineEdit()
        self.run.setPlaceholderText("e.g. åk 2")
        form = QFormLayout()
        form.addRow("Athlete", self.athlete)
        form.addRow("Date", self.date)
        form.addRow("Discipline", self.discipline)
        form.addRow("Place", self.place)
        form.addRow("Run", self.run)
        for edit in (self.athlete, self.date, self.place, self.run):
            edit.editingFinished.connect(self._store_run)
        # Not currentTextChanged: that fires per keystroke, one undo step per letter.
        self.discipline.activated.connect(self._store_run)
        self.discipline.lineEdit().editingFinished.connect(self._store_run)

        marker_row = QHBoxLayout()
        marker_row.setSpacing(4)
        for kind, text, key, what in MARKER_BUTTONS:
            button = QPushButton(f"{text} ({key})")
            button.setToolTip(f"Mark {what} on the frame on screen ({key})")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _=False, k=kind: self.marker_requested.emit(k))
            marker_row.addWidget(button)
        hint = QLabel("Ctrl+← / Ctrl+→ jumps between markers; drag them on the timeline.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(placeholder-text);")

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Marker", "Time", "Split", "Elapsed"])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 10)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setToolTip(
            "Split: since the previous start/gate/finish (for edge changes: the turn time).\n"
            "Elapsed: since the first start/gate in this clip. Double-click to go there."
        )
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        compare = QPushButton("Compare runs...")
        compare.clicked.connect(self.compare_requested)
        export = QPushButton("Export CSV...")
        export.clicked.connect(self.export_requested)
        buttons = QHBoxLayout()
        buttons.addWidget(compare)
        buttons.addWidget(export)
        for button in (compare, export):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addSpacing(4)
        layout.addLayout(marker_row)
        layout.addWidget(hint)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.summary)
        layout.addLayout(buttons)
        self.set_document(None)

    # --- document ------------------------------------------------------------------------

    def set_document(self, document: ClipDocument | None) -> None:
        self.document = document
        self.setEnabled(document is not None)
        if document is not None:
            document.markers_changed.connect(self.refresh_markers)
            document.run_changed.connect(self.refresh_run)
        self.refresh_run()
        self.refresh_markers()

    def refresh_run(self) -> None:
        run = self.document.data.run if self.document else RunInfo()
        with QSignalBlocker(self.discipline):
            for edit, value in (
                (self.athlete, run.athlete),
                (self.date, run.date),
                (self.place, run.place),
                (self.run, run.run),
            ):
                edit.setText(value)
            self.discipline.setCurrentText(run.discipline)

    def _store_run(self) -> None:
        if self.document:
            self.document.set_run(
                RunInfo(
                    athlete=self.athlete.text().strip(),
                    date=self.date.text().strip(),
                    discipline=self.discipline.currentText().strip().upper(),
                    place=self.place.text().strip(),
                    run=self.run.text().strip(),
                )
            )

    def refresh_markers(self) -> None:
        markers = self.document.data.markers if self.document else []
        rows = split_table(markers)
        self.table.setRowCount(len(rows))
        bold = QFont(self.font())
        bold.setBold(True)
        for r, row in enumerate(rows):
            m = row.marker
            split = seconds(row.split)
            if m.kind == "edge" and row.split is not None:
                split = f"turn {row.split:.2f}"
            cells = [m.name, seconds(m.time), split, seconds(row.elapsed)]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, m.id)
                if c:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                if m.kind in ("start", "gate", "finish") and c in (0, 3):
                    item.setFont(bold)
                if m.kind == "edge":
                    item.setForeground(QColor("#f2b705") if is_dark() else QColor(150, 120, 0))
                self.table.setItem(r, c, item)
        self.summary.setText(self._summary(markers))

    @staticmethod
    def _summary(markers) -> str:
        lines = []
        span = timed_span(markers)
        if span:
            first, last = span
            lines.append(f"<b>{first.name} → {last.name}: {last.time - first.time:.2f} s</b>")
        turns = turn_summary(markers)
        if turns.count:
            spread = f" ± {turns.stdev:.2f}" if turns.stdev is not None else ""
            lines.append(f"Turns: {turns.count}, average {turns.mean:.2f}{spread} s")
        if not lines:
            lines.append("No timing yet: mark gates while stepping or in slow motion.")
        return "<br>".join(lines)

    def show_frame(self, frame: int) -> None:
        """Highlight the marker row(s) at the current frame."""
        ids = {m.id for m in self.document.markers_at(frame)} if self.document else set()
        with QSignalBlocker(self.table):
            self.table.clearSelection()
            for r in range(self.table.rowCount()):
                item = self.table.item(r, 0)
                if item and item.data(Qt.ItemDataRole.UserRole) in ids:
                    self.table.selectRow(r)

    # --- interaction ---------------------------------------------------------------------

    def _marker_in_row(self, row: int):
        item = self.table.item(row, 0)
        if item is None or self.document is None:
            return None
        return self.document.data.marker(item.data(Qt.ItemDataRole.UserRole))

    def _on_double_click(self, row: int, column: int) -> None:
        marker = self._marker_in_row(row)
        if marker:
            self.seek_requested.emit(marker.frame)

    def _on_context_menu(self, pos: QPoint) -> None:
        marker = self._marker_in_row(self.table.rowAt(pos.y()))
        if marker:
            self.marker_menu_requested.emit(marker.id, self.table.viewport().mapToGlobal(pos))
