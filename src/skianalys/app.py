import sys
from pathlib import Path


def self_test(report: Path) -> int:
    """Check that this build (e.g. the packaged .exe, which has no console) can load the
    UI, run the pose models and encode video. Writes the result to ``report``; returns
    an exit code."""
    try:
        import tempfile

        import av
        import numpy as np

        import skianalys.ui.main_window  # noqa: F401  (every UI module and pyqtgraph load)
        from skianalys.core.pose.estimator import Detector, PoseModel
        from skianalys.core.pose.models import DETECTOR, POSE, find_model

        with (  # what video export needs
            tempfile.TemporaryDirectory() as tmp,
            av.open(str(Path(tmp) / "test.mp4"), "w") as out,
        ):
            stream = out.add_stream("libx264", rate=25)
            stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
            for _ in range(3):
                image = np.zeros((64, 64, 4), np.uint8)
                out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgra")))
            out.mux(stream.encode())

        paths = [find_model(spec) for spec in (DETECTOR, POSE)]
        if None in paths:
            report.write_text("ok: video; models not downloaded yet (fetched on first tracking)\n")
            return 0
        frame = np.full((720, 1280, 3), 200, np.uint8)
        boxes, _ = Detector(paths[0])(frame)
        kps, scores = PoseModel(paths[1])(frame, np.array([600, 300, 680, 500], np.float32))
        report.write_text(
            f"ok: video encoding, detector {len(boxes)} boxes, pose {kps.shape}, "
            f"models in {paths[0].parent}\n"
        )
        return 0
    except Exception as exc:
        report.write_text(f"failed: {exc!r}\n")
        return 1


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        sys.exit(self_test(Path(sys.argv[2])))

    from PySide6.QtWidgets import QApplication

    from skianalys import __version__
    from skianalys.ui.icon import app_icon
    from skianalys.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Skianalys")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(app_icon())
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_video(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
