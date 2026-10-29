"""The start page shown while no video is open: open a video, or pick a recent one."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from skianalys.core.clipdata import load_clip_data
from skianalys.core.pose.track import pose_path
from skianalys.ui.icon import app_icon
from skianalys.ui.icons import set_icon
from skianalys.ui.theme import muted

STEPS = (
    "<b>1</b>&nbsp; Open a video (or drop it on this window)",
    "<b>2</b>&nbsp; Mark gates with <b>G</b> while stepping, and track the skier with <b>T</b>",
    "<b>3</b>&nbsp; Compare runs, draw on the frame, export a video or a snapshot",
)


def describe(video: Path) -> str:
    """One line about a recent video: run details, markers, tracking."""
    if not video.exists():
        return "File not found"
    try:
        data = load_clip_data(video)
    except Exception:  # an unreadable sidecar shouldn't break the start page
        return str(video.parent)
    run = data.run
    parts = [p for p in (run.athlete, run.discipline, run.place, run.date, run.run) if p]
    gates = sum(m.kind == "gate" for m in data.markers)
    if gates:
        parts.append(f"{gates} gate{'s' if gates != 1 else ''}")
    if pose_path(video).exists():
        parts.append("tracked")
    return " · ".join(parts) or str(video.parent)


class WelcomePage(QWidget):
    open_requested = Signal()
    file_chosen = Signal(str)
    guide_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        logo = QLabel()
        logo.setPixmap(app_icon().pixmap(64, 64))
        title = QLabel("Skianalys")
        font = title.font()
        font.setPointSizeF(font.pointSizeF() * 2.2)
        font.setWeight(QFont.Weight.DemiBold)
        title.setFont(font)
        subtitle = QLabel("Video analysis for alpine skiing")
        self._muted = [subtitle]
        heading = QHBoxLayout()
        heading.addWidget(logo)
        text = QVBoxLayout()
        text.setSpacing(0)
        text.addWidget(title)
        text.addWidget(subtitle)
        heading.addLayout(text)
        heading.addStretch()

        self.open_button = QPushButton("  Open video...")
        set_icon(self.open_button, "open")
        self.open_button.setIconSize(QSize(22, 22))
        self.open_button.setMinimumHeight(44)
        self.open_button.setDefault(True)
        self.open_button.setStyleSheet("font-size: 11pt; padding: 6px 22px;")
        self.open_button.clicked.connect(self.open_requested)
        drop = QLabel("or drag a video onto this window (two: side by side)  ·  Ctrl+O")
        self._muted.append(drop)
        open_row = QHBoxLayout()
        open_row.addWidget(self.open_button)
        open_row.addWidget(drop)
        open_row.addStretch()

        self.recent_title = QLabel("<b>Recent videos</b>")
        self.recent = QListWidget()
        self.recent.setSpacing(1)
        self.recent.setCursor(Qt.CursorShape.PointingHandCursor)
        self.recent.itemClicked.connect(self._on_item)
        self.recent.itemActivated.connect(self._on_item)

        steps = QLabel("<br>".join(STEPS))
        steps.setTextFormat(Qt.TextFormat.RichText)
        guide = QPushButton("Read the user guide (F1)")
        set_icon(guide, "help")
        guide.setFlat(True)
        guide.setCursor(Qt.CursorShape.PointingHandCursor)
        guide.clicked.connect(self.guide_requested)
        guide_row = QHBoxLayout()
        guide_row.addWidget(guide)
        guide_row.addStretch()

        column = QVBoxLayout()
        column.setSpacing(14)
        column.addLayout(heading)
        column.addSpacing(10)
        column.addLayout(open_row)
        column.addSpacing(10)
        column.addWidget(self.recent_title)
        column.addWidget(self.recent, 1)
        column.addWidget(QLabel("<b>How it works</b>"))
        column.addWidget(steps)
        column.addLayout(guide_row)
        inner = QWidget()
        inner.setLayout(column)
        inner.setMaximumWidth(760)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(32, 32, 32, 24)
        outer.addStretch(1)
        outer.addWidget(inner, 6)
        outer.addStretch(1)
        self.set_recent([])

    def set_recent(self, files: list[str]) -> None:
        for label in self._muted:
            label.setStyleSheet(f"color: {muted().name()};")
        self.recent.clear()
        self.recent_title.setVisible(bool(files))
        self.recent.setVisible(bool(files))
        dim = muted().name()
        for f in files:
            video = Path(f)
            item = QListWidgetItem(self.recent)
            item.setData(Qt.ItemDataRole.UserRole, f)
            item.setToolTip(f)
            label = QLabel(
                f"<b>{video.name}</b><br><span style='color:{dim}'>{describe(video)}</span>"
            )
            label.setContentsMargins(8, 5, 8, 5)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            if not video.exists():
                label.setEnabled(False)
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            item.setSizeHint(label.sizeHint())
            self.recent.setItemWidget(item, label)

    def _on_item(self, item: QListWidgetItem) -> None:
        if item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self.file_chosen.emit(item.data(Qt.ItemDataRole.UserRole))
