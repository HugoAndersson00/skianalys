import sys
from pathlib import Path


def self_test(report: Path) -> int:
    """Check that the pose models load and run in this build (e.g. the packaged .exe,
    which has no console). Writes the result to ``report``; returns an exit code."""
    try:
        import numpy as np

        from skianalys.core.pose.estimator import Detector, PoseModel
        from skianalys.core.pose.models import DETECTOR, POSE, find_model

        paths = [find_model(spec) for spec in (DETECTOR, POSE)]
        if None in paths:
            report.write_text("models not downloaded yet (they are fetched on first tracking)\n")
            return 0
        frame = np.full((720, 1280, 3), 200, np.uint8)
        boxes, _ = Detector(paths[0])(frame)
        kps, scores = PoseModel(paths[1])(frame, np.array([600, 300, 680, 500], np.float32))
        report.write_text(f"ok: detector {len(boxes)} boxes, pose {kps.shape}\n")
        return 0
    except Exception as exc:
        report.write_text(f"failed: {exc!r}\n")
        return 1


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        sys.exit(self_test(Path(sys.argv[2])))

    from PySide6.QtWidgets import QApplication

    from skianalys.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Skianalys")
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_video(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
