# PyInstaller spec for Skianalys. Run through build.ps1, which downloads the pose models
# first and passes their paths in SKIANALYS_MODELS.
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent  # noqa: F821 (defined by PyInstaller)
models = [p for p in os.environ.get("SKIANALYS_MODELS", "").split(os.pathsep) if p]
if not models:
    raise SystemExit("SKIANALYS_MODELS is not set: run build.ps1")

# Never imported by the app (pyqtgraph does need QtOpenGL, QtSvg and QtTest).
EXCLUDES = [
    "cv2",
    "rtmlib",
    "tkinter",
    "unittest",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtWebEngineCore",
    "PySide6.QtMultimedia",
]
# Qt libraries pulled in as plugins/dependencies but not needed by a widgets app.
DROP = ("opengl32sw", "qt6quick", "qt6qml", "qt6pdf", "qt6network", "qt6virtualkeyboard")

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    datas=[(m, "models") for m in models] + collect_data_files("tzdata")
        + collect_data_files("skianalys.core.feedback", includes=["*.json"])
        + copy_metadata("garmin-fit-sdk")
        + copy_metadata("keyring") + copy_metadata("openai")
        + [(str(ROOT / "src/skianalys/assets/garmin-example.fit"), "skianalys/assets")],
    hiddenimports=["garmin_fit_sdk", "keyring.backends.Windows"] + collect_submodules("tzdata"),
    excludes=EXCLUDES,
    noarchive=False,
)
a.binaries = [b for b in a.binaries if not any(d in Path(b[0]).name.lower() for d in DROP)]
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Skianalys",
    console=False,
    icon=str(ROOT / "build" / "skianalys.ico"),
)
COLLECT(exe, a.binaries, a.datas, name="Skianalys")  # noqa: F821
