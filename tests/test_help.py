"""The in-app user guide, and that it matches the app's real shortcuts."""

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest

from skianalys.ui.help_guide import SECTIONS, guide_html
from skianalys.ui.main_window import MainWindow

# Shortcuts the guide describes in other words (e.g. "Right / Left ... Shift: 10 frames").
DESCRIBED_DIFFERENTLY = {
    "Shift+Right",
    "Shift+Left",
    "Backspace",
    "Ctrl+Shift+Z",
    "End",
    "Ctrl++",
    "Ctrl+-",
}


def test_f1_opens_the_guide_once(qtbot, tmp_path):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    with qtbot.waitExposed(w):
        w.show()
    w.activateWindow()  # shortcuts only reach the active window
    qtbot.waitUntil(w.isActiveWindow, timeout=3000)
    QTest.keyClick(w, Qt.Key.Key_F1)
    guide = w._guide
    assert guide is not None and guide.isVisible()
    w.show_guide()
    assert w._guide is guide  # the same window is brought forward, not a new one
    html = guide.browser.toHtml()
    for _anchor, title in SECTIONS:
        assert title in html


def test_guide_lists_every_shortcut(qtbot, tmp_path):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    text = guide_html()
    actions = [a for m in w.menuBar().actions() for a in m.menu().actions()]
    actions += w.drawing_toolbar.actions()
    missing = []
    for action in actions:
        for key in action.shortcuts():
            name = key.toString(QKeySequence.SequenceFormat.PortableText)
            if name in DESCRIBED_DIFFERENTLY or name.isdigit():
                continue
            if name not in text and name.replace("Del", "Delete") not in text:
                missing.append(f"{action.text()} [{name}]")
    assert missing == []
