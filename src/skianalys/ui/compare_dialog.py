"""Compare runs: split times gate by gate, and technique averaged over their turns."""

from __future__ import annotations

import logging
import math
from pathlib import Path

from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.analysis.runs import ClipAnalysis, analyse_file
from skianalys.core.analysis.turns import averages
from skianalys.core.clipdata import ClipData, clips_with_data
from skianalys.core.csvexport import write_csv
from skianalys.core.markers import TIMING_KINDS
from skianalys.core.timing import Comparison, Run, compare

log = logging.getLogger(__name__)

GAIN = QColor("#1f9d4a")
TECHNIQUE_KEYS = (
    "Duration (s)",
    "Max inclination (°)",
    "Max angulation (°)",
    "Outside knee min (°)",
    "Inside knee min (°)",
    "Peak at (% of turn)",
)
LOSS = QColor("#d0342c")


def describe(data: ClipData) -> str:
    points = sorted((m for m in data.markers if m.kind in TIMING_KINDS), key=lambda m: m.time)
    span = f"{points[0].name} → {points[-1].name}" if len(points) >= 2 else "not timed"
    session = " ".join(p for p in (data.run.date, data.run.discipline, data.run.place) if p)
    return f"{session}  ·  {span}" if session else span


def timed(data: ClipData) -> bool:
    return sum(m.kind in TIMING_KINDS for m in data.markers) >= 2


class CompareDialog(QDialog):
    """Lists the timed runs in a folder; ticked runs are compared over the course points
    (start, gates, finish) they all have."""

    def __init__(self, folder: str | Path, current: Path | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare runs")
        self.resize(1000, 560)
        self.current = current
        self.comparison: Comparison | None = None
        self.side_by_side: tuple[Path, Path] | None = None  # chosen with the button
        self._analyses: dict[Path, ClipAnalysis | None] = {}
        self.clips = [(video, data) for video, data in clips_with_data(folder) if timed(data)]
        current_data = next((d for v, d in self.clips if v == current), None)
        self.session = current_data.run.session_key if current_data else None

        self.same_session = QCheckBox("Only runs from the same session (date, discipline, place)")
        self.same_session.setChecked(self.session is not None)
        self.same_session.setEnabled(self.session is not None)
        self.same_session.toggled.connect(self._fill_list)
        self.run_list = QListWidget()
        self.run_list.itemChanged.connect(self._update)

        self.show_elapsed = QRadioButton("Time from first common point")
        self.show_section = QRadioButton("Time per section (gate to gate)")
        self.show_elapsed.setChecked(True)
        self.show_elapsed.toggled.connect(self._update)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.info = QLabel()
        self.info.setWordWrap(True)
        export = QPushButton("Export CSV...")
        export.clicked.connect(self.export_csv)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        self.side_button = QPushButton("Side by side...")
        self.side_button.setToolTip("Watch the two ticked runs side by side, synced at a gate")
        self.side_button.clicked.connect(self._choose_side_by_side)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("<b>Runs</b> (with at least two timing markers)"))
        left_layout.addWidget(self.same_session)
        left_layout.addWidget(self.run_list)
        times_tab = QWidget()
        right_layout = QVBoxLayout(times_tab)
        modes = QHBoxLayout()
        modes.addWidget(self.show_elapsed)
        modes.addWidget(self.show_section)
        modes.addStretch()
        right_layout.addLayout(modes)
        right_layout.addWidget(self.table, 1)
        right_layout.addWidget(self.info)
        self.technique = QTableWidget()
        self.technique.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.technique.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.technique_info = QLabel()
        self.technique_info.setWordWrap(True)
        technique_tab = QWidget()
        technique_layout = QVBoxLayout(technique_tab)
        technique_layout.addWidget(self.technique, 1)
        technique_layout.addWidget(self.technique_info)
        self.tabs = QTabWidget()
        self.tabs.addTab(times_tab, "Times")
        self.tabs.addTab(technique_tab, "Technique")
        self.tabs.currentChanged.connect(self._update_technique)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.tabs)
        splitter.setSizes([330, 670])
        buttons = QHBoxLayout()
        buttons.addWidget(self.side_button)
        buttons.addStretch()
        buttons.addWidget(export)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addLayout(buttons)
        self._fill_list()

    # --- run list ------------------------------------------------------------------------

    def _fill_list(self) -> None:
        only_session = self.same_session.isChecked()
        with_signals_blocked = self.run_list.blockSignals(True)
        self.run_list.clear()
        for video, data in self.clips:
            if only_session and data.run.session_key != self.session:
                continue
            name = data.run.display_name(video.stem)
            item = QListWidgetItem(f"{name}\n{describe(data)}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if only_session else Qt.CheckState.Unchecked)
            if video == self.current:
                item.setCheckState(Qt.CheckState.Checked)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            item.setData(Qt.ItemDataRole.UserRole, str(video))
            item.setToolTip(str(video))
            self.run_list.addItem(item)
        self.run_list.blockSignals(with_signals_blocked)
        self._update()

    def selected_paths(self) -> list[Path]:
        return [
            Path(self.run_list.item(i).data(Qt.ItemDataRole.UserRole))
            for i in range(self.run_list.count())
            if self.run_list.item(i).checkState() == Qt.CheckState.Checked
        ]

    def selected_runs(self) -> list[Run]:
        by_path = dict(self.clips)
        return [
            Run(by_path[p].run.display_name(p.stem), by_path[p].markers)
            for p in self.selected_paths()
        ]

    def _choose_side_by_side(self) -> None:
        paths = self.selected_paths()
        if len(paths) == 2:
            if paths[1] == self.current:  # the clip being worked on goes on the left
                paths.reverse()
            self.side_by_side = (paths[0], paths[1])
            self.accept()

    # --- table ---------------------------------------------------------------------------

    def _update(self) -> None:
        runs = self.selected_runs()
        self.side_button.setEnabled(len(runs) == 2)
        self.comparison = compare(runs) if len(runs) >= 2 else None
        self._update_technique()
        self.table.clear()
        c = self.comparison
        if c is None:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            if not self.clips:
                self.info.setText(
                    "No timed runs in this folder yet: mark gates in a few clips first."
                )
            elif len(runs) < 2:
                self.info.setText("Tick at least two runs to compare them.")
            else:
                self.info.setText(
                    "The ticked runs have fewer than two gates in common. Check that gates "
                    "use the course's gate numbers (right-click a gate → Set gate number)."
                )
            return

        order = c.total_order  # fastest first
        sections = self.show_section.isChecked()
        self.table.setRowCount(len(c.keys) + 1)
        self.table.setColumnCount(len(order))
        self.table.setHorizontalHeaderLabels([c.runs[r].name for r in order])
        self.table.setVerticalHeaderLabels(
            [
                c.label(i) if not sections or i == 0 else f"{c.label(i - 1)} → {c.label(i)}"
                for i in range(len(c.keys))
            ]
            + ["Total"]
        )
        bold = QFont(self.font())
        bold.setBold(True)
        for col, r in enumerate(order):
            for i in range(len(c.keys)):
                if sections:
                    value, delta = c.section[r][i], c.section_delta(r, i)
                else:
                    value, delta = c.elapsed[r][i], c.elapsed_delta(r, i)
                self.table.setItem(i, col, self._cell(value, delta, i > 0))
            total = c.elapsed[r][-1]
            item = self._cell(total, c.elapsed_delta(r, len(c.keys) - 1), True)
            item.setFont(bold)
            self.table.setItem(len(c.keys), col, item)
        self.info.setText(
            f"Compared over {c.label(0)} → {c.label(len(c.keys) - 1)}, the part of the "
            f"course all {len(order)} runs have. Differences are against the best time at "
            "each point: green is the best, red shows time lost."
        )

    @staticmethod
    def _cell(value: float | None, delta: float | None, show_delta: bool) -> QTableWidgetItem:
        if value is None:
            return QTableWidgetItem("")
        text = f"{value:.2f}"
        if show_delta and delta is not None:
            text += "   (best)" if abs(delta) < 0.005 else f"   +{delta:.2f}"
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if show_delta and delta is not None:
            item.setForeground(GAIN if abs(delta) < 0.005 else LOSS)
        return item

    # --- export --------------------------------------------------------------------------

    # --- technique -----------------------------------------------------------------------

    def analysis(self, video: Path) -> ClipAnalysis | None:
        """The clip's metrics and turns, from its saved tracking (cached)."""
        if video not in self._analyses:
            try:
                self._analyses[video] = analyse_file(video, dict(self.clips)[video])
            except Exception:  # unreadable tracking: shown as not tracked
                log.exception("Could not analyse %s", video)
                self._analyses[video] = None
        return self._analyses[video]

    def _technique_columns(self) -> list[tuple[str, list | None]]:
        """(run name, its turn stats or None) per ticked run, fastest first if timed."""
        paths = self.selected_paths()
        c = self.comparison
        order = c.total_order if c else range(len(paths))
        columns = []
        for r in order:
            video = paths[r]
            name = dict(self.clips)[video].run.display_name(video.stem)
            analysis = self.analysis(video) if self.tabs.currentIndex() == 1 else None
            if analysis is None:
                columns.append((name, None))
            elif c is not None:  # only the part of the course every run has
                points = c.runs[r].points()
                columns.append(
                    (name, analysis.stats_between(points[c.keys[0]], points[c.keys[-1]]))
                )
            else:
                columns.append((name, analysis.stats))
        return columns

    def _update_technique(self) -> None:
        if self.tabs.currentIndex() != 1:
            return
        columns = self._technique_columns()
        rows = [("Turns (left / right)", None, None)] + [
            (f"{key} – {side}", key, side) for key in TECHNIQUE_KEYS for side in ("left", "right")
        ]
        self.technique.clear()
        self.technique.setColumnCount(len(columns))
        self.technique.setRowCount(len(rows))
        self.technique.setHorizontalHeaderLabels([name for name, _ in columns])
        self.technique.setVerticalHeaderLabels([label for label, _, _ in rows])
        for col, (_, stats) in enumerate(columns):
            for row, (_, key, side) in enumerate(rows):
                if stats is None:
                    text = "not tracked" if row == 0 else ""
                elif key is None:
                    left = sum(s.turn.side == "left" for s in stats)
                    text = f"{left} / {len(stats) - left}"
                else:
                    value = averages(stats, side).get(key, math.nan)
                    text = (
                        "–"
                        if math.isnan(value)
                        else (f"{value:.2f}" if key == "Duration (s)" else f"{value:.0f}")
                    )
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.technique.setItem(row, col, item)
        c = self.comparison
        where = (
            f"turns between {c.label(0)} and {c.label(len(c.keys) - 1)}, the part every run has"
            if c
            else "all complete turns in each clip"
        )
        self.technique_info.setText(
            f"Averages over the {where}. Runs need tracking (Analysis → Track skier). Left and "
            "right are as seen in the video. Inclination and angulation compare well between "
            "runs filmed from the same spot, best from behind or in front."
        )

    def export_csv(self) -> None:
        if self.tabs.currentIndex() == 1:
            self._export_technique()
            return
        c = self.comparison
        if c is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export comparison", "comparison.csv", "CSV (*.csv)"
        )
        if not path:
            return
        order = c.total_order
        header = ["Point"]
        for r in order:
            name = c.runs[r].name
            header += [f"{name} time", f"{name} +best", f"{name} section", f"{name} +best section"]
        rows = []
        for i in range(len(c.keys)):
            row = [c.label(i)]
            for r in order:
                row += [
                    c.elapsed[r][i],
                    c.elapsed_delta(r, i),
                    c.section[r][i],
                    c.section_delta(r, i),
                ]
            rows.append(row)
        write_csv(path, header, rows, decimal_point=QLocale().decimalPoint())

    def _export_technique(self) -> None:
        columns = self._technique_columns()
        if not columns:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export technique", "technique.csv", "CSV (*.csv)"
        )
        if not path:
            return
        header = ["Measure", "Side", *(name for name, _ in columns)]
        rows = []
        for key in TECHNIQUE_KEYS:
            for side in ("left", "right"):
                values = [
                    averages(stats, side).get(key) if stats is not None else None
                    for _, stats in columns
                ]
                rows.append(
                    [key, side, *(None if v is None or math.isnan(v) else v for v in values)]
                )
        write_csv(path, header, rows, decimal_point=QLocale().decimalPoint())
