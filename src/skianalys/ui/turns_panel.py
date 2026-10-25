"""Side panel: one row per turn, with averages for left and right turns."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.analysis.turns import TurnStats, averages

COLUMNS = [
    ("Turn", None),
    ("Side", None),
    ("Dur. s", "Duration (s)"),
    ("Incl. °", "Max inclination (°)"),
    ("Ang. °", "Max angulation (°)"),
    ("Out knee °", "Outside knee min (°)"),
    ("In knee °", "Inside knee min (°)"),
    ("Peak %", "Peak at (% of turn)"),
]
SIDE_COLORS = {"left": QColor("#0277bd"), "right": QColor("#d84315")}
HELP = (
    "Incl.: peak inclination toward the inside (feet to centre of mass). "
    "Ang.: peak angulation (legs more inclined than the upper body). "
    "Knees: most bent (180 = straight). Peak %: when inclination peaks within the turn. "
    "Peaks ignore the 10 % most extreme frames. Inclination and angulation are best from "
    "a camera behind or in front of the skier; from the side they mostly show fore/aft."
)


def _fmt(value: float, key: str | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.2f}" if key == "Duration (s)" else f"{value:.0f}"


class TurnsPanel(QWidget):
    seek_requested = Signal(int)
    export_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.stats: list[TurnStats] = []
        self.source = QLabel()
        self.source.setWordWrap(True)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c for c, _ in COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setToolTip(HELP)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        export = QPushButton("Export CSV...")
        export.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        export.clicked.connect(self.export_requested)
        note = QLabel(HELP)
        note.setWordWrap(True)
        note.setStyleSheet("color: palette(mid);")
        layout = QVBoxLayout(self)
        layout.addWidget(self.source)
        layout.addWidget(self.table, 1)
        layout.addWidget(note)
        layout.addWidget(export)
        self.set_stats([], None)

    def set_stats(self, stats: list[TurnStats], times) -> None:
        self.stats = stats
        if not stats:
            self.source.setText(
                "No turns yet. Track the skier (T); turns are found from the inclination, or "
                "from edge change markers (E) when the clip has at least two."
            )
            self.table.setRowCount(0)
            return
        how = (
            "from your edge change markers"
            if stats[0].turn.source == "markers"
            else "detected from the inclination (mark edge changes with E to set them yourself)"
        )
        self.source.setText(f"<b>{len(stats)} complete turns</b>, {how}.")
        summary = [
            (
                f"Left ({sum(s.turn.side == 'left' for s in stats)})",
                averages(stats, "left"),
                "left",
            ),
            (
                f"Right ({sum(s.turn.side == 'right' for s in stats)})",
                averages(stats, "right"),
                "right",
            ),
            ("All", averages(stats), None),
        ]
        self.table.setRowCount(len(stats) + len(summary))
        for row, s in enumerate(stats):
            values = s.values()
            cells = [str(row + 1), s.turn.side, *(_fmt(values[k], k) for _, k in COLUMNS[2:])]
            self._fill_row(row, cells, s.turn.side, s.turn.start)
        bold = QFont(self.font())
        bold.setBold(True)
        for i, (label, values, side) in enumerate(summary):
            row = len(stats) + i
            cells = ["Avg", label, *(_fmt(values.get(k, math.nan), k) for _, k in COLUMNS[2:])]
            self._fill_row(row, cells, side, None, bold)

    def _fill_row(self, row: int, cells, side, frame, font=None) -> None:
        for column, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, frame)
            if column >= 2:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if column == 1 and side in SIDE_COLORS:
                item.setForeground(SIDE_COLORS[side])
            if font is not None:
                item.setFont(font)
            self.table.setItem(row, column, item)

    def _on_double_click(self, row: int, column: int) -> None:
        item = self.table.item(row, 0)
        frame = item.data(Qt.ItemDataRole.UserRole) if item else None
        if frame is not None:
            self.seek_requested.emit(int(frame))
