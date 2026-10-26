"""A message on top of the video: what to do now (e.g. click the skier to track), or a
short confirmation (e.g. that a gate was marked) where the eyes already are."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QLabel, QWidget

MAX_SIZE = 16777215  # Qt's QWIDGETSIZE_MAX

MARGIN = 14


class Banner(QLabel):
    def __init__(self, over: QWidget) -> None:
        super().__init__(over)
        self.over = over
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        # Fixed colours: it sits on the video, whatever the theme.
        self.setStyleSheet(
            "background: rgba(18, 18, 20, 215); color: #f2f2f2; border-radius: 8px;"
            "padding: 8px 16px; font-size: 11pt;"
        )
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self._bottom = False
        over.installEventFilter(self)
        self.hide()

    def show_message(self, text: str, timeout_ms: int = 0, bottom: bool = False) -> None:
        """Show ``text`` (rich text); with a timeout it goes away by itself. Short
        confirmations go at the bottom, out of the way of the skier more often."""
        self.setText(text)
        self._bottom = bottom
        self._place()
        self.show()
        self.raise_()
        if timeout_ms:
            self._timer.start(timeout_ms)
        else:
            self._timer.stop()

    def clear(self) -> None:
        self._timer.stop()
        self.hide()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Resize and self.isVisible():
            self._place()
        return False

    def _place(self) -> None:
        self.setMinimumSize(0, 0)
        self.setMaximumSize(MAX_SIZE, MAX_SIZE)
        self.setWordWrap(False)  # the text's natural width; wrap only if it doesn't fit
        natural = self.sizeHint()
        width = min(natural.width(), max(self.over.width() - 2 * MARGIN, 100))
        height = natural.height()
        if width < natural.width():
            self.setWordWrap(True)
            height = self.heightForWidth(width)
        self.setFixedSize(width, height)
        y = self.over.height() - height - MARGIN if self._bottom else MARGIN
        self.move((self.over.width() - width) // 2, y)
