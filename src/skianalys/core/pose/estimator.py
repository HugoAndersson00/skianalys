"""Person detection (YOLOX) and body keypoints (RTMPose) with onnxruntime.

Pre- and post-processing are adapted from rtmlib (Apache-2.0,
https://github.com/Tau-J/rtmlib), which follows OpenMMLab's MMPose. Images are BGR
uint8 arrays, as the models were run in the pose spike.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from skianalys.core.pose.models import DETECTOR, POSE, ModelSpec

MEAN = np.array((123.675, 116.28, 103.53), np.float32)
STD = np.array((58.395, 57.12, 57.375), np.float32)
BOX_PADDING = 1.25  # RTMPose looks at the person box enlarged by this factor
DETECTION_THRESHOLD = 0.3


def _session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3  # errors only
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def default_threads() -> int:
    """Leave cores free for decoding and the UI while tracking runs in the background."""
    return max(1, (os.cpu_count() or 2) // 2)


class Detector:
    """YOLOX trained on people (incl. sports and art); the model includes NMS."""

    def __init__(self, path: Path, spec: ModelSpec = DETECTOR, threads: int | None = None):
        self.session = _session(path, threads or default_threads())
        self.input = self.session.get_inputs()[0].name
        self.width, self.height = spec.input_size

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Boxes (N, 4) as x1, y1, x2, y2 in image pixels, and scores (N,)."""
        ratio = min(self.height / image.shape[0], self.width / image.shape[1])
        resized = cv2.resize(
            image,
            (int(image.shape[1] * ratio), int(image.shape[0] * ratio)),
            interpolation=cv2.INTER_LINEAR,
        )
        padded = np.full((self.height, self.width, 3), 114, np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        out = self.session.run(None, {self.input: blob})[0]  # (1, N, 5): box + score
        boxes, scores = out[0, :, :4] / ratio, out[0, :, 4]
        keep = scores > DETECTION_THRESHOLD
        return boxes[keep].astype(np.float32), scores[keep].astype(np.float32)


class PoseModel:
    """RTMPose (SimCC): 17 keypoints for one person box."""

    def __init__(self, path: Path, spec: ModelSpec = POSE, threads: int | None = None):
        self.session = _session(path, threads or default_threads())
        self.input = self.session.get_inputs()[0].name
        self.width, self.height = spec.input_size

    def __call__(self, image: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keypoints (17, 2) in image pixels and their confidence (17,)."""
        x1, y1, x2, y2 = (float(v) for v in box)
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
        scale = np.array([x2 - x1, y2 - y1], np.float32) * BOX_PADDING
        # Same aspect ratio as the model input.
        aspect = self.width / self.height
        if scale[0] > scale[1] * aspect:
            scale = np.array([scale[0], scale[0] / aspect], np.float32)
        else:
            scale = np.array([scale[1] * aspect, scale[1]], np.float32)
        size = (self.width, self.height)
        crop = cv2.warpAffine(
            image, _crop_matrix(center, scale, size), size, flags=cv2.INTER_LINEAR
        )
        blob = ((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        simcc_x, simcc_y = self.session.run(None, {self.input: np.ascontiguousarray(blob)})
        # SimCC: one classification per axis, at twice the input resolution.
        xs, ys = simcc_x[0].argmax(1), simcc_y[0].argmax(1)
        scores = 0.5 * (simcc_x[0].max(1) + simcc_y[0].max(1))
        locs = np.stack([xs, ys], axis=1).astype(np.float32) / 2.0
        keypoints = (
            locs / np.array([self.width, self.height], np.float32) * scale + center - scale / 2
        )
        return keypoints.astype(np.float32), scores.astype(np.float32)


def _crop_matrix(center: np.ndarray, scale: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Affine matrix mapping the box (center, scale) onto an image of ``size``."""
    w, h = size
    src = np.array(
        [center, center + [0, -scale[0] / 2], center + [-scale[0] / 2, -scale[0] / 2]],
        np.float32,
    )
    dst = np.array([[w / 2, h / 2], [w / 2, h / 2 - w / 2], [0, h / 2 - w / 2]], np.float32)
    return cv2.getAffineTransform(src, dst)
