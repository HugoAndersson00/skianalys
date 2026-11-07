# Plan: Alpine Ski Video Analysis — desktop app

## Context
A coach wants a desktop tool (Windows) for analyzing their team's alpine skiing training video.
General-purpose tools (Kinovea, Dartfish, OnForm) don't understand skiing: turns, gates,
edge changes, angulation/inclination. Goal: one app that does frame-accurate playback with
drawing tools, side-by-side run comparison, gate/split timing, and AI body tracking that turns
pose data into ski-specific metrics per turn. Greenfield: `C:\Users\elev\Desktop\projekt` is
empty. Python 3.12, Node 22 and git are installed. The user is an experienced developer.

## Tech stack
| Concern | Choice | Why |
|---|---|---|
| GUI | **PySide6** (Qt 6, LGPL) | Native desktop, QGraphicsView fits overlays/zoom, good threading |
| Decoding | **PyAV** (FFmpeg) | Frame-accurate seeking on PTS; handles variable-frame-rate (VFR) phone video, 120/240 fps slow-mo |
| Image ops | OpenCV (`opencv-python-headless`), NumPy | Crops, resize, rendering for export |
| Pose | **rtmlib** (YOLOX-tiny detector + RTMPose-m, ONNX, Apache-2.0) | Top-down detect→crop→pose works on small, distant skiers; no PyTorch needed. Chosen by the pose spike (below) |
| Inference | onnxruntime (CPU) | The spike showed DirectML on Intel UHD is no faster than the CPU |
| Tracking | ByteTrack-style IoU tracker (small, own code or `supervision`) | Keep the chosen skier's ID through spray/gates |
| Smoothing | One-Euro filter + Savitzky–Golay for derivatives | Steady angles without killing fast edge changes |
| Plots | pyqtgraph | Fast, timeline-synced angle graphs |
| Storage | Project folder: `project.json` + `pose/*.npz` cache | Readable, diffable, easy to migrate |
| Tooling | uv, ruff, pytest, pytest-qt, PyInstaller for the .exe | |

## Architecture
Strict split: `core/` has no Qt imports (testable, reusable); `ui/` is Qt only.

```
skianalys/
  pyproject.toml
  src/skianalys/
    app.py                  # entry point
    core/
      video/decoder.py      # PyAV wrapper: seek(frame_idx|pts), frame cache (LRU), prefetch thread
      video/clip.py         # Clip metadata: fps, VFR timestamp table, rotation, duration
      project.py            # Project/Athlete/Session/Clip model, JSON (de)serialization + schema version
      annotations.py        # Line, Angle, Circle, Arrow, Freehand, Text; time range or keyframed; video coordinates
      markers.py            # Marker types: start, gate N, finish, edge change, custom
      timing.py             # Splits, turn rhythm, cross-run comparison tables
      pose/pipeline.py      # rtmlib detect+pose, target selection, tracking, writes npz cache
      pose/smoothing.py     # One-Euro, gap interpolation, confidence masking
      analysis/metrics.py   # Joint angles + ski metrics (below)
      analysis/turns.py     # Turn segmentation from inclination sign changes / markers
      export/video.py       # Render overlays into MP4 (PyAV)
      export/report.py      # CSV + PNG snapshots (PDF later)
    ui/
      main_window.py
      player_widget.py      # QGraphicsView: video frame + overlay layer, zoom/pan
      timeline.py           # Scrubber with markers, turn bands, metric sparkline
      tools/                # One class per drawing tool
      compare_view.py       # Two players, linked transport, sync offset, overlay mode
      graphs_panel.py       # pyqtgraph metric plots, cursor synced to playhead
      workers.py            # QThread/QRunnable for pose jobs, progress, cancel
  tests/
```

Key design points:
- **Time is the PTS, not frame_index/fps.** Phone video is often VFR, and fixed-fps maths makes split times wrong.
  Build a per-clip timestamp table on import.
- **All annotations live in video pixel coordinates** and map through the view transform, so zoom/pan/export stay correct.
- **Pose is computed once in the background** and cached per clip (`keypoints[T,17,3]`, plus bbox/track id). The UI only reads the cache.
- Undo/redo via `QUndoStack` from the first drawing tool onward.

## Ski-specific metrics (2D, per frame and per turn)
- Knee and hip flexion (left/right), ankle-knee-hip alignment
- **Inclination**: line from the ankles' midpoint to the centre of mass vs. a vertical reference
- **Angulation**: angle between the lower body (ankle→hip) and upper body (hip→shoulder) lines
- Shoulder line vs. hip line (counter-rotation / separation) and shoulder tilt
- Fore-aft: horizontal offset of the hips from the ankles, normalized by shank length
- Stance width normalized by hip width
- Turn segmentation: an edge change is where inclination crosses zero (hysteresis); markers can override it. Per-turn max/mean, time to max edge, turn duration.
- **Vertical reference calibration**: the user draws a line along a gate pole or tree once per clip (or per segment if the camera tilts). All lean angles are measured against it.

Caveat to show in the UI: these are 2D projected angles. They compare well for the same camera position across runs, not as absolute 3D values.

## Milestones (each one gives a usable app)
Status: all milestones M0-M7 done (2026-10-25), version 1.0.0. M7 replaced OpenCV with numpy resampling (pose results within 0.4 px), bundles the models, drops unused Qt modules (exe 370 MB without models -> 289 MB with them; zip 150 MB) and self-tests the build. M6 approximates the centre of mass a quarter of the way from hips to shoulders, uses robust (10/90 %) per-turn peaks, and determines the inside knee from the lean direction rather than left/right labels. Fore/aft was left out: it needs a side view and the direction of travel. M5 uses its own port of rtmlib's YOLOX/RTMPose code on onnxruntime (no rtmlib dependency), models downloaded once to %LOCALAPPDATA%\Skianalys\models. Per-clip sidecar files hold run details, drawings and markers; the video folder acts as the project (no separate project file). Real footage is 1080p50 H.264 from one camera, GOP 24.

1. **M0 Setup**: git init, uv project, ruff/pytest, CI-free local scripts, an app window that opens a video.
2. **M1 Player**: frame-accurate stepping, scrubbing, speed 0.05×–2×, J/K/L + arrow keys, zoom/pan, loop region, recent files.
3. **M2 Drawing tools**: line, angle (3-point, live degrees), circle, arrow, freehand, text. Each is either shown for a time range or pinned to one frame. Styles, undo/redo, saved to the project.
4. **M3 Markers & timing**: hotkeys for start/gate/finish/edge change, a splits table, run-vs-run delta table, turn rhythm, CSV export.
5. **M4 Compare**: two-up view; sync two clips on any shared marker (e.g. gate 3); linked playback with an adjustable offset; overlay/onion-skin mode with opacity and a manual scale/offset alignment.
6. **M5 Pose**: background job with a progress bar. The user clicks the skier on one frame to choose the track. Smoothing, a skeleton overlay toggle, angle graphs synced to the playhead, and a keypoint confidence check that greys out unreliable frames.
   Spike findings that M5 must handle: run the detector every 5th frame and follow the skeleton in between; re-acquire near the last position when lost; correct left/right leg swaps (side views) with temporal consistency; smooth over time.
7. **M6 Ski metrics**: vertical calibration tool, turn segmentation, per-turn stats panel, metric comparison between two runs in the compare view.
8. **M7 Export & packaging**: annotated MP4 export (drawings plus skeleton), snapshot PNGs, CSV, a PyInstaller .exe with the ONNX models bundled.

Later or optional: PDF coach reports, athlete database/history trends, ski detection for ski-angle estimates (needs a custom-trained model), a camera-pan stabilization option, and exporting the overlay as video.

**Overlay with locked gates (2026-11-07).** The side-by-side page's Overlay view lays run B over run A with the gates lined up, for two runs filmed from the same spot (panning and zooming).
- **Model:** `core/video/registration.py`. B's frame b maps onto A's frame a by `inv(H_A[a]) @ W @ H_B[b]`, where H is each run's camera motion and W is the "course map". The motion only predicts; every synced frame pair is matched directly, B's slope against A's with the skiers masked out (patch phase correlation at 480 px, 32 px patch grid, always fitting at least shift + zoom).
- **Smoothing:** measured frames are not averaged, because averaging through the camera motion brings back its frame-to-frame jitter and the gates shimmer. Weak matches that disagree with their neighbours are dropped. Strong matches (≥ 20 patches, ≤ 1.5 px misfit) are always kept, because camera motion fails in spray and glare where a direct match still works. Gaps are filled through the motion when it agrees from both sides, otherwise by interpolating on screen. Unmatched frames get a second try with a guess from both sides.
- **Tie:** the first tie is a zoom search (0.70-1.37) at the sync point. **Pin gates** adds hand-clicked ties.
- **Accuracy:** on synthetic runs (15 % zoom difference, independent drift) the median gate-base error is 0.08 px, the max 0.35 px, and the frame-to-frame jitter at most 0.35 px. On Björnrike GS (Hugo A (5) vs Hugo R, same spot, different light) 99 % of frames matched with about 1 px patch misfit. Gate bases line up to about a pixel; pole tops show a few px of parallax because the camera stood slightly differently.
- **Speed:** about 0.1 s per frame pair on the laptop, plus camera motion for untracked clips. It runs in `ui/align_job.py` and is saved as `<A>.skianalys.overlay-<B>.npz`.
- **Ghost skier:** `core/video/ghost.py` cuts B's skier out by the difference from A's lined-up background, inside B's tracked box and corrected for lighting. The skeleton is always included, and where A's skier is, only the skeleton counts.
- **UI:** `ui/overlay.py` (RunOverlay, PinSession); X shows B's whole frame to check the gates.

## Pose spike results (2026-10-25, `spikes/pose_spike.py`, output in `media/pose_test/`)
Tested on the coach's laptop (i5-1235U, Intel UHD, 8 GB) with four clips: close indoor SL with motion blur, a distant GS skier (~95 px tall), dense SL gates with people in frame, and Hirscher GS at 720p.
- **Found the skier:** in 93–100% of frames on team clips. The tracker held the right skier with other people in frame and gates crossing the body.
- **Confidence:** with YOLOX-tiny + RTMPose-m, 90–100% of frames have shoulders, hips, knees and ankles at ≥ 0.5 confidence. Knees drop to 77% in heavy motion blur.
- **Speed:** detector every 5th frame gives 42 ms/frame (2.7× faster than every frame, same or better quality), so a 30 s clip takes about 1–3 min. RTMPose-x is 4× slower; its median joint difference from RTMPose-m is under 2 px.
- **Whole-body metrics are robust:** lean from the ankle midpoint to the shoulder midpoint differs only 0.4° (median) between models.
- **Single-joint angles are noisy on small skiers:** knee angle differs by a median of 6–7°, and by 35° at the 90th percentile, mostly from left/right leg swaps in side views. They need swap correction and smoothing, and are more trustworthy on close footage.
- **Fails on extreme World-Cup angulation** (Hirscher lying on the snow) and when the skier is hidden behind a gate panel. Confidence usually drops there, so those frames can be greyed out.

## Risks and mitigations
- **Small or distant skier, motion blur, snow spray, white suits on snow**: top-down crop with upscaling, letting the user pick the target, gap interpolation and confidence masking. Test early on real clips (M5 spike can run in parallel with M1).
- **Camera panning and zoom**: angles are measured within the frame, so they are fine. Overlay compare needs manual alignment first.
- **Seek performance on long 4K clips**: LRU frame cache, a prefetch thread, an optional proxy transcode to 1080p on import.

## Verification
- Unit tests (pytest) for `core/`:
  - decoder seek accuracy: seek to N, decode, compare with sequential decode N; includes a VFR test file
  - timing maths on known timestamps
  - metrics on synthetic keypoints with known angles
  - turn segmentation on a synthetic sine-wave inclination
  - project JSON round-trip
- UI tests (pytest-qt): open a clip, step frames, draw an angle and check the stored value, save and reload the project.
- Manual end-to-end with a reference set of 3–5 real training clips (phone 30/60/120 fps, side and front views): time a run against known gate timestamps, check that pose angles match manually drawn angles within a few degrees, export an annotated MP4 and play it in VLC.
- Pose spike done (see results above): quality and speed are acceptable on the coach's laptop.
