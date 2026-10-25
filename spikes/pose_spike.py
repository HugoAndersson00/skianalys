"""Pose-estimation spike: can RTMPose find a skier's joints in our footage, and how fast?

Throwaway research code (not part of the app). Needs extra packages:
  pip install --no-deps rtmlib && pip install opencv-python-headless tqdm
For one clip it writes, into --out:
  <name>.mp4         video with skeleton and box, joints coloured by confidence
  <name>_sheet.png   close-up crops of evenly spaced frames, for quick inspection
  <name>.npz         keypoints (T, 17, 2), scores (T, 17), boxes, source per frame
  <name>.json        summary: coverage, confidence per body part, speed

Usage:
  python spikes/pose_spike.py CLIP [--start N] [--frames N] [--det tiny|m|x] [--pose s|m|x]
                               [--det-every N] [--device cpu|dml] [--target X,Y] [--out DIR]
  python spikes/pose_spike.py CLIP --bench      # speed of every mode x device, 20 frames
"""

from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from rtmlib.tools import base
from rtmlib.tools.object_detection import YOLOX
from rtmlib.tools.pose_estimation import RTMPose
from rtmlib.tools.solution.body import Body

from skianalys.core.video import VideoDecoder

base.RTMLIB_SETTINGS["onnxruntime"]["dml"] = "DmlExecutionProvider"  # Windows GPU

# COCO-17 keypoints
NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow",
    "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]  # fmt: skip
GROUPS = {
    "head": [0, 1, 2, 3, 4],
    "shoulders": [5, 6],
    "arms": [7, 8, 9, 10],
    "hips": [11, 12],
    "knees": [13, 14],
    "ankles": [15, 16],
}
BONES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
]  # fmt: skip
GOOD, OK = 0.5, 0.3  # confidence thresholds for colouring and statistics


# Detector and pose model sizes can be mixed: the detector dominates the cost.
DET_SIZES = {"tiny": "lightweight", "m": "balanced", "x": "performance"}
POSE_SIZES = {"s": "lightweight", "m": "balanced", "x": "performance"}


def load_models(det_size: str, pose_size: str, device: str):
    d, p = Body.MODE[DET_SIZES[det_size]], Body.MODE[POSE_SIZES[pose_size]]
    det = YOLOX(d["det"], model_input_size=d["det_input_size"], device=device)
    pose = RTMPose(p["pose"], model_input_size=p["pose_input_size"], device=device)
    return det, pose


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_from_keypoints(kps, scores, frame_shape, pad=0.25):
    good = kps[scores > OK]
    if len(good) < 4:
        return None
    (x1, y1), (x2, y2) = good.min(0), good.max(0)
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 - pad * w, x2 + pad * w
    y1, y2 = y1 - pad * h, y2 + pad * h
    H, W = frame_shape[:2]
    return np.array([max(0, x1), max(0, y1), min(W, x2), min(H, y2)])


def pick_target(boxes, previous, target_point):
    """Index of the box to follow: closest to --target at first, then best overlap."""
    if len(boxes) == 0:
        return None
    if previous is None:
        if target_point is not None:
            cx = (boxes[:, 0] + boxes[:, 2]) / 2
            cy = (boxes[:, 1] + boxes[:, 3]) / 2
            return int(np.argmin(np.hypot(cx - target_point[0], cy - target_point[1])))
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return int(np.argmax(areas))
    overlaps = [iou(b, previous) for b in boxes]
    best = int(np.argmax(overlaps))
    return best if overlaps[best] > 0.1 else None


def colour(score):  # BGR
    return (80, 220, 80) if score >= GOOD else (0, 170, 255) if score >= OK else (60, 60, 255)


def draw(img, box, kps, scores, source):
    if box is not None:
        c = (255, 255, 255) if source == "det" else (0, 200, 255)
        cv2.rectangle(img, tuple(map(int, box[:2])), tuple(map(int, box[2:4])), c, 1)
    if kps is None:
        return
    for a, b in BONES:
        s = min(scores[a], scores[b])
        cv2.line(img, tuple(map(int, kps[a])), tuple(map(int, kps[b])), colour(s), 2, cv2.LINE_AA)
    for p, s in zip(kps, scores, strict=True):
        cv2.circle(img, tuple(map(int, p)), 3, colour(s), -1, cv2.LINE_AA)


def run(args) -> dict:
    clip = Path(args.clip)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{clip.stem}_det-{args.det}_pose-{args.pose}_every{args.det_every}"
    name = name.replace(" ", "_")
    det, pose = load_models(args.det, args.pose, args.device)
    target = tuple(map(float, args.target.split(","))) if args.target else None

    decoder = VideoDecoder(clip, pixel_format="bgr24")
    end = min(args.start + args.frames, len(decoder))
    n = end - args.start
    all_kps = np.zeros((n, 17, 2), np.float32)
    all_scores = np.zeros((n, 17), np.float32)
    all_boxes = np.full((n, 4), np.nan, np.float32)
    sources: list[str] = []
    t_det, t_pose = [], []

    fps = decoder.info.average_fps
    writer = av.open(str(out / f"{name}.mp4"), "w")
    stream = writer.add_stream("libx264", rate=Fraction(round(fps * 1000), 1000))
    stream.width, stream.height = 960, 540
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "veryfast"}

    previous = None  # box being followed
    prev_kps = prev_scores = None
    last_center = None
    lost = 0
    for k, i in enumerate(range(args.start, end)):
        img = decoder.frame(i)
        run_detector = previous is None or lost > 0 or k % args.det_every == 0
        chosen = None
        if run_detector:
            t0 = time.perf_counter()
            boxes = np.asarray(det(img)).reshape(-1, 4)
            t_det.append(time.perf_counter() - t0)
            chosen = pick_target(boxes, previous, target)
        if chosen is not None:
            box, source = boxes[chosen], "det"
        elif prev_kps is not None and lost < 10:  # no detection: follow the skeleton
            box = box_from_keypoints(prev_kps, prev_scores, img.shape)
            source = "track" if box is not None else "none"
        else:
            box, source = None, "none"

        kps = scores = None
        if box is not None:
            t2 = time.perf_counter()
            k_all, s_all = pose(img, bboxes=[box])
            t_pose.append(time.perf_counter() - t2)
            kps, scores = k_all[0], s_all[0]
            lost = lost + 1 if scores.mean() < OK else 0  # low: probably not a person
            if lost:
                source = "none"  # don't count a skeleton we don't believe
            else:
                all_kps[k], all_scores[k], all_boxes[k] = kps, scores, box
                last_center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            previous, prev_kps, prev_scores = box, kps, scores
        else:
            lost += 1
        if lost >= 10:
            # Lost: search the whole frame again, preferring the last known position.
            previous = prev_kps = prev_scores = None
            target = last_center or target
            lost = 0
        sources.append(source)

        vis = img.copy()
        draw(vis, box, kps, scores, source)
        cv2.putText(vis, f"frame {i}  {source}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
        small = cv2.resize(vis, (960, 540), interpolation=cv2.INTER_AREA)
        frame = av.VideoFrame.from_ndarray(small, format="bgr24")
        writer.mux(stream.encode(frame))
        if k % 50 == 0:
            print(f"  {k}/{n} frames", flush=True)
    writer.mux(stream.encode())
    writer.close()

    np.savez_compressed(
        out / f"{name}.npz", keypoints=all_kps, scores=all_scores, boxes=all_boxes,
        source=np.array(sources), start=args.start,
    )  # fmt: skip
    make_sheet(
        decoder, args.start, all_kps, all_scores, all_boxes, sources, out / f"{name}_sheet.png"
    )
    decoder.close()

    tracked = np.array([s != "none" for s in sources])
    sc = all_scores[tracked]
    summary = {
        "clip": clip.name,
        "frames": n,
        "range": [args.start, end - 1],
        "det": args.det,
        "pose": args.pose,
        "det_every": args.det_every,
        "device": args.device,
        "coverage": {s: round(sources.count(s) / n, 3) for s in ("det", "track", "none")},
        "mean_confidence": {
            g: round(float(sc[:, idx].mean()), 3) if len(sc) else 0 for g, idx in GROUPS.items()
        },  # fmt: skip
        "share_good(>=0.5)": {
            g: round(float((sc[:, idx].min(1) >= GOOD).mean()), 3) if len(sc) else 0
            for g, idx in GROUPS.items()
        },  # fmt: skip
        "ms_per_frame": {
            "detector_when_run": round(1000 * float(np.median(t_det)), 1) if t_det else None,
            "detector_runs": len(t_det),
            "pose": round(1000 * float(np.median(t_pose)), 1) if t_pose else None,
            "average_total": round(1000 * (sum(t_det) + sum(t_pose)) / n, 1),
        },
    }
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
    return summary


def make_sheet(decoder, start, kps, scores, boxes, sources, path, count=8):
    """Close-ups of evenly spaced tracked frames, 2 rows x 4."""
    tracked = [k for k, s in enumerate(sources) if s != "none"]
    if not tracked:
        return
    picks = [tracked[round(j * (len(tracked) - 1) / (count - 1))] for j in range(count)]
    tiles = []
    for k in picks:
        img = decoder.frame(start + k).copy()
        draw(img, boxes[k], kps[k], scores[k], sources[k])
        x1, y1, x2, y2 = boxes[k]
        cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.75 + 20
        H, W = img.shape[:2]
        crop = img[int(max(0, cy - half)):int(min(H, cy + half)),
                   int(max(0, cx - half)):int(min(W, cx + half))]  # fmt: skip
        tile = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f"{start + k} {sources[k]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
        tiles.append(tile)
    rows = [np.hstack(tiles[:4]), np.hstack(tiles[4:8])]
    # cv2.imwrite mangles non-ASCII paths (å, ä, ö) on Windows: encode, then write.
    path.write_bytes(cv2.imencode(".png", np.vstack(rows))[1].tobytes())


def bench(args) -> None:
    decoder = VideoDecoder(args.clip, pixel_format="bgr24")
    frames = [decoder.frame(args.start + k) for k in range(20)]
    for mode, (d_size, p_size) in {"lightweight": ("tiny", "s"), "balanced": ("m", "m"),
                                   "performance": ("x", "x")}.items():  # fmt: skip
        for device in ("cpu", "dml"):
            try:
                det, pose = load_models(d_size, p_size, device)
            except Exception as exc:
                print(f"{mode:12} {device}: failed ({exc})")
                continue
            box = None
            for img in frames[:3]:  # warm-up
                b = np.asarray(det(img)).reshape(-1, 4)
                box = b[0] if len(b) else [0, 0, img.shape[1], img.shape[0]]
                pose(img, bboxes=[box])
            t0 = time.perf_counter()
            for img in frames:
                det(img)
            t1 = time.perf_counter()
            for img in frames:
                pose(img, bboxes=[box])
            t2 = time.perf_counter()
            d, p = (t1 - t0) / 20 * 1000, (t2 - t1) / 20 * 1000
            print(f"{mode:12} {device}: detector {d:6.1f} ms  pose {p:6.1f} ms  "
                  f"= {1000 / (d + p):5.1f} fps", flush=True)  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("clip")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--det", default="tiny", choices=list(DET_SIZES))
    parser.add_argument("--pose", default="m", choices=list(POSE_SIZES))
    parser.add_argument("--det-every", type=int, default=1, help="run the detector every N frames")
    parser.add_argument("--device", default="cpu", choices=["cpu", "dml"])
    parser.add_argument("--target", help="x,y of the skier in the first frame (video pixels)")
    parser.add_argument("--out", default="media/pose_test")
    parser.add_argument("--bench", action="store_true")
    a = parser.parse_args()
    if a.bench:
        bench(a)
    else:
        print(json.dumps(run(a), indent=1))
