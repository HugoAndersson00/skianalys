"""Exporting a clip as an MP4 with the skeleton and a caption burned in. (Drawings are
temporary, for the frame on screen: share those with a snapshot.)"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QProgressDialog,
    QPushButton,
    QWidget,
)

from skianalys.core.pose.follow import FRAME_HEIGHTS, follow_path, follow_rect, typical_height
from skianalys.core.video import ClipInfo, VideoDecoder
from skianalys.ui.render import FrameRenderer, even_size, qimage_to_bgra

SPEEDS = ((1, "Normal speed"), (2, "Half speed (0.5×)"), (4, "Quarter speed (0.25×)"))
HEIGHTS = ((0, "Original size"), (1080, "1080p"), (720, "720p"), (540, "540p"))


@dataclass
class ExportOptions:
    path: Path
    start: int
    end: int  # inclusive
    repeat: int  # each frame written this many times: slow motion at a normal frame rate
    height: int  # 0 = original
    skeleton: bool = True
    caption: bool = True
    follow: bool = False  # crop around the tracked skier, like the follow cam
    ski_path: bool = False


class ExportDialog(QDialog):
    """Choose the range, speed, size, overlays and file name."""

    def __init__(
        self,
        info: ClipInfo,
        default_path: Path,
        ranges: list[tuple[str, int, int]],
        has_pose: bool,
        parent: QWidget | None = None,
        has_ski_path: bool = False,
        ski_path_on: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export video")
        self.info = info
        self.range_box = QComboBox()
        for label, start, end in ranges:
            self.range_box.addItem(label, (start, end))
        self.speed_box = QComboBox()
        for repeat, label in SPEEDS:
            self.speed_box.addItem(label, repeat)
        self.size_box = QComboBox()
        for height, label in HEIGHTS:
            if height == 0 or height < info.height:
                text = f"{label} ({info.width}×{info.height})" if height == 0 else label
                self.size_box.addItem(text, height)
        self.skeleton = QCheckBox("Skeleton")
        self.caption = QCheckBox("Caption (athlete, time, turn, angles)")
        for box in (self.skeleton, self.caption):
            box.setChecked(True)
        self.follow = QCheckBox("Follow the skier (zoomed in)")
        self.follow.setToolTip(
            "Crop the video around the tracked skier, like the follow cam. A distant skier "
            "is enlarged a lot: choose a smaller size (e.g. 720p) to keep it sharp."
        )
        self.follow.setEnabled(has_pose)
        self.ski_path = QCheckBox("Ski path")
        self.ski_path.setToolTip("The line the skis draw on the snow (as shown in the app)")
        self.ski_path.setEnabled(has_ski_path)
        self.ski_path.setChecked(has_ski_path and ski_path_on)
        self.skeleton.setEnabled(has_pose)
        self.skeleton.setChecked(has_pose)
        self.path = QLineEdit(str(default_path))
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        path_row = QHBoxLayout()
        path_row.addWidget(self.path, 1)
        path_row.addWidget(browse)

        form = QFormLayout(self)
        form.addRow("Part", self.range_box)
        form.addRow("Speed", self.speed_box)
        form.addRow("Size", self.size_box)
        form.addRow("Show", self.skeleton)
        form.addRow("", self.ski_path)
        form.addRow("", self.caption)
        form.addRow("Camera", self.follow)
        form.addRow("File", path_row)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export video", self.path.text(), "MP4 video (*.mp4)"
        )
        if path:
            self.path.setText(path)

    def options(self) -> ExportOptions:
        start, end = self.range_box.currentData()
        return ExportOptions(
            path=Path(self.path.text()),
            start=start,
            end=end,
            repeat=self.speed_box.currentData(),
            height=self.size_box.currentData(),
            skeleton=self.skeleton.isChecked() and self.skeleton.isEnabled(),
            caption=self.caption.isChecked(),
            follow=self.follow.isChecked() and self.follow.isEnabled(),
            ski_path=self.ski_path.isChecked() and self.ski_path.isEnabled(),
        )


def export_video(
    video: Path,
    renderer: FrameRenderer,
    options: ExportOptions,
    progress=None,
) -> bool:
    """Write the export. ``progress(done, total) -> bool`` returns False to cancel.
    Returns True when finished; a cancelled export leaves no file behind."""
    info = renderer.info
    if options.height:
        size = even_size(info.width * options.height / info.height, options.height)
    else:
        size = even_size(info.width, info.height)
    fps = Fraction(round((info.average_fps or 25) * 1000), 1000)
    path = crop_height = None
    if options.follow and renderer.pose is not None:
        path = follow_path(renderer.pose, info.average_fps or 25)
        height = typical_height(renderer.pose)
        crop_height = height * FRAME_HEIGHTS if height else None
    total = options.end - options.start + 1
    out_path = options.path.with_suffix(".mp4")
    ok = False
    with VideoDecoder(video, pixel_format="bgra", cache_size=8) as decoder:
        container = av.open(str(out_path), "w")
        try:
            stream = container.add_stream("libx264", rate=fps)
            stream.width, stream.height = size
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "20", "preset": "veryfast"}
            for done, index in enumerate(range(options.start, options.end + 1)):
                if progress and not progress(done, total):
                    return False
                source = None
                if path is not None and crop_height:
                    source = follow_rect(path[index], crop_height, (info.width, info.height))
                rendered = renderer.render(index, decoder.frame(index), size, source)
                image = qimage_to_bgra(rendered)
                frame = av.VideoFrame.from_ndarray(image, format="bgra")
                for _ in range(options.repeat):
                    container.mux(stream.encode(frame))
            container.mux(stream.encode())
            ok = True
        finally:
            container.close()
            if not ok:
                out_path.unlink(missing_ok=True)
    if progress:
        progress(total, total)
    return True


def run_with_progress(parent: QWidget, video: Path, renderer: FrameRenderer, options) -> bool:
    """export_video with a progress dialog (Cancel stops it)."""
    dialog = QProgressDialog("Exporting video...", "Cancel", 0, 100, parent)
    dialog.setWindowTitle("Export video")
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setMinimumDuration(0)

    def progress(done: int, total: int) -> bool:
        dialog.setMaximum(total)
        dialog.setValue(done)
        QApplication.processEvents()
        return not dialog.wasCanceled()

    try:
        return export_video(video, renderer, options, progress)
    finally:
        dialog.close()
