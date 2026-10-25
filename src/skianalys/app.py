import sys

from PySide6.QtWidgets import QApplication

from skianalys.ui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Skianalys")
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_video(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
