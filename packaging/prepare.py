"""Build preparation (run by build.ps1): make sure the pose models are downloaded and
write the app icon as .ico. Prints the model paths, separated by os.pathsep."""

import os
import sys
from pathlib import Path

from PySide6.QtGui import QGuiApplication

from skianalys.core.pose.models import DETECTOR, POSE, ensure_model
from skianalys.ui.icon import icon_image


def main() -> None:
    build = Path(sys.argv[1])
    build.mkdir(parents=True, exist_ok=True)
    app = QGuiApplication([])  # QPainter needs it for the icon
    if not icon_image(256).save(str(build / "skianalys.ico")):
        raise SystemExit("could not write the icon")
    del app
    paths = [str(ensure_model(spec)) for spec in (DETECTOR, POSE)]
    print(os.pathsep.join(paths))


if __name__ == "__main__":
    main()
