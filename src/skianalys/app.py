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
        from openai import AsyncOpenAI
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QApplication

        import skianalys.ui.main_window  # noqa: F401  (every UI module and pyqtgraph load)
        from skianalys.core.feedback.biomech.rules import elements
        from skianalys.core.feedback.coach import AiCoaching
        from skianalys.core.feedback.credentials import _vault
        from skianalys.core.feedback.knowledge import catalogue
        from skianalys.core.feedback.provider import jpeg_data_url
        from skianalys.core.pose.estimator import Detector, PoseModel
        from skianalys.core.pose.models import DETECTOR, POSE, find_model
        from skianalys.ui.icons import ICONS, render

        # Offline packaging checks: no key access or paid API request.
        assert len(catalogue()["sources"]) >= 10
        assert AiCoaching.model_json_schema()["properties"]["work_on"]
        assert len(elements()) >= 10
        assert jpeg_data_url(np.zeros((64, 64, 3), np.uint8), 64).startswith("data:image/jpeg;")
        assert _vault().__class__.__name__ == "WinVaultKeyring"
        assert AsyncOpenAI

        _app = QApplication.instance() or QApplication(["skianalys", "-platform", "offscreen"])
        icon = render(ICONS["play"], QColor("#ffffff"), 24).toImage()  # needs Qt's SVG support
        if icon.pixelColor(12, 12).alpha() == 0:
            raise RuntimeError("toolbar icons don't render (Qt SVG missing?)")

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

        from skianalys.core.garmin.alignment import CaptureMetadata
        from skianalys.core.garmin.fit import decode_fit

        capture = CaptureMetadata("2026-07-01T12:00:00")
        assert capture.utc_ms("Europe/Stockholm") < capture.utc_ms("UTC")
        metadata, samples = decode_fit(Path(__file__).with_name("assets") / "garmin-example.fit")
        assert len(metadata["runs"]) == 2 and len(samples) == 13
        assert metadata["runs"][0]["duration_ms"] == 4500

        paths = [find_model(spec) for spec in (DETECTOR, POSE)]
        if None in paths:
            report.write_text(
                "ok: video, Garmin FIT, timezones and feedback; models not downloaded yet "
                "(fetched on first tracking)\n"
            )
            return 0
        frame = np.full((720, 1280, 3), 200, np.uint8)
        boxes, _ = Detector(paths[0])(frame)
        kps, scores = PoseModel(paths[1])(frame, np.array([600, 300, 680, 500], np.float32))
        report.write_text(
            f"ok: video, Garmin FIT, timezones and feedback; detector {len(boxes)} boxes, "
            f"pose {kps.shape}, "
            f"models in {paths[0].parent}\n"
        )
        return 0
    except Exception as exc:
        report.write_text(f"failed: {exc!r}\n")
        return 1


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        sys.exit(self_test(Path(sys.argv[2])))

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from skianalys import __version__
    from skianalys.ui.icon import app_icon
    from skianalys.ui.main_window import MainWindow
    from skianalys.ui.theme import apply_theme

    app = QApplication(sys.argv)
    app.setApplicationName("Skianalys")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(app_icon())
    settings = QSettings("Skianalys", "Skianalys")
    apply_theme(settings.value("theme", "dark") == "dark")  # before the window: its icons
    window = MainWindow(settings)
    window.show()
    if len(sys.argv) > 1:
        window.open_video(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
