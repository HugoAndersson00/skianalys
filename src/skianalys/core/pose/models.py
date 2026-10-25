"""The ONNX model files: where they live and how they are downloaded (once).

Models are OpenMMLab's RTMPose release (Apache-2.0), the same files rtmlib uses.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_BASE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"


@dataclass(frozen=True)
class ModelSpec:
    name: str  # file name without extension
    input_size: tuple[int, int]  # (width, height) the model expects
    size_mb: int  # roughly, for the download message

    @property
    def url(self) -> str:
        return f"{_BASE}{self.name}.zip"

    @property
    def filename(self) -> str:
        return f"{self.name}.onnx"


# Chosen by the pose spike: small detector, medium pose model (see docs/PLAN.md).
DETECTOR = ModelSpec("yolox_tiny_8xb8-300e_humanart-6f3252f9", (416, 416), 20)
POSE = ModelSpec("rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504", (192, 256), 52)

Progress = Callable[[int, int], None]  # bytes done, bytes total (0 if unknown)


def model_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "Skianalys" / "models"


def bundled_dir() -> Path | None:
    """Models shipped inside the packaged app (PyInstaller unpacks data to _MEIPASS)."""
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) / "models" if base else None


def _candidates(spec: ModelSpec) -> list[Path]:
    rtmlib_cache = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints"
    bundled = bundled_dir()
    found = [bundled / spec.filename] if bundled else []
    return [*found, model_dir() / spec.filename, rtmlib_cache / spec.filename]


def find_model(spec: ModelSpec) -> Path | None:
    """A local copy of the model, if there is one (also reuses rtmlib's cache)."""
    return next((p for p in _candidates(spec) if p.is_file()), None)


def download_model(spec: ModelSpec, progress: Progress | None = None) -> Path:
    """Download and unpack the model into model_dir(). Returns the .onnx path."""
    target = model_dir() / spec.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "model.zip"
        with urllib.request.urlopen(spec.url, timeout=60) as response, open(archive, "wb") as f:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while chunk := response.read(1 << 16):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        with zipfile.ZipFile(archive) as z:
            member = next(n for n in z.namelist() if n.endswith(".onnx"))
            with z.open(member) as src, open(Path(tmp) / spec.filename, "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.replace(Path(tmp) / spec.filename, target)
    return target


def ensure_model(spec: ModelSpec, progress: Progress | None = None) -> Path:
    return find_model(spec) or download_model(spec, progress)
