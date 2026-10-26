# Skianalys

Desktop app for analyzing alpine skiing video: frame-accurate playback, drawing tools,
run comparison, gate/split timing and pose-based ski metrics.

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m skianalys          # run the app
.\.venv\Scripts\python -m pytest             # run tests
.\.venv\Scripts\python -m ruff check .       # lint
```

You can also open a video directly: `.\.venv\Scripts\python -m skianalys "C:\path\to\run.mp4"`

## Build a Windows .exe

```powershell
.\build.ps1         # -> dist\Skianalys\Skianalys.exe (about 290 MB, pose models included)
.\build.ps1 -Zip    # ... and dist\Skianalys-<version>.zip (about 150 MB) to share
```

The build downloads the pose models once if needed, bundles them (tracking then works
offline from the first run), and finishes by running the built app's self-test
(`Skianalys.exe --self-test report.txt`); it fails if the models can't run. To install
on another PC, unzip anywhere and run `Skianalys.exe`; the .exe needs the `_internal`
folder next to it. Nothing else is required. If PowerShell blocks the script, run
`powershell -ExecutionPolicy Bypass -File .\build.ps1`.

Licences: the app bundles Qt (LGPL), FFmpeg with x264 via PyAV (GPL), ONNX Runtime
(MIT) and OpenMMLab's RTMPose/YOLOX models (Apache-2.0). That is fine for the team's own
use; distributing the .exe more widely means following the GPL (e.g. offering the
source code).

## Layout

- `src/skianalys/core/` – pure Python (no Qt): video decoding, project model, analysis
- `src/skianalys/ui/` – PySide6 widgets

## The window

- **Start page**: open a video, or click one of the recent videos; each shows its run
  details, number of gates and whether it is tracked.
- **Toolbar** (top): Open, Track skier, Skeleton, Ski path (arrow: trail or whole run),
  Follow, Compare runs, Side by side, Snapshot (arrow: save as a file), Export video and
  the guide. Tooltips give each button's key.
- **Drawing tools** in a strip left of the video; the colour and line width buttons at its
  bottom. **Player controls** under the video: first / previous / play / next / last,
  time and frame, speed and loop.
- **Panels** (Timing, Turns, Angles) can be moved and closed; the layout is remembered,
  View → Reset panel layout restores it. The Timing panel has buttons for each marker.
- **Dark theme** by default; View → Dark theme switches to light.
- Instructions (e.g. "click the skier") and confirmations (e.g. "Gate 4 at 0:03.22") are
  shown on the video.

## Player shortcuts

| Key | Action |
|---|---|
| Ctrl+O | Open video (File → Open recent for the last 10) |
| Ctrl+W | Close the video, back to the start page |
| Space | Play / pause |
| L / K / J | Play forward / pause / play backwards (press L or J again: faster) |
| Up / Down | Faster / slower (0.05× – 2×) |
| Left / Right | Step one frame |
| Shift+Left / Shift+Right | Step 10 frames |
| Home / End | First / last frame |
| I / O | Set loop in / out point (loop turns on when both are set) |
| P / X | Loop on/off / clear loop |
| Mouse wheel | Zoom around the pointer (Ctrl+Plus / Ctrl+Minus zoom the centre) |
| Drag (zoomed) | Pan |
| Ctrl+0 or double-click | Fit to window |
| C | Follow cam: zoom in and keep the tracked skier centred (see Body tracking) |
| R | Ski path on / off (see Ski path) |

Click or drag on the timeline to scrub.

## Drawing

| Key | Tool |
|---|---|
| 1 | Select: click to select, drag to move, drag the white handles to reshape |
| 2 / 3 | Line / arrow: drag (hold Shift to snap to 45°) |
| 4 | Angle: click first point, vertex, second point; shows the angle in degrees |
| 5 | Circle: drag from the centre |
| 6 | Freehand: drag |
| 7 | Text: click, type |
| 8 | Vertical reference: drag along a gate pole (see Technique metrics) |
| Esc | Cancel the drawing in progress, deselect, or go back to Select |
| Delete | Delete the selected drawing |
| Ctrl+Z / Ctrl+Y | Undo / redo |

Drawings work like a telestrator: draw on a paused frame to explain it, and they
disappear as soon as the video moves on (play, step or scrub); they are not saved and
don't come back on replays. To keep a drawn frame, copy or save a snapshot first
(Ctrl+Shift+C / Ctrl+Shift+S). Vertical references (8) are the exception: they are saved,
because the technique metrics are measured against them. Middle-drag pans while zoomed in.

Help → **User guide** (F1) explains every feature inside the app.

## Timing

| Key | Marker on the frame shown |
|---|---|
| S / F | Start / finish |
| G | Gate, numbered automatically (one after the previous gate) |
| E | Edge change (turn rhythm is the time between edge changes) |
| M | Free mark (right-click → Rename) |
| Ctrl+← / Ctrl+→ | Jump to the previous / next marker |
| Delete | Delete the selected drawing, else the marker(s) on this frame |

Markers can be added while playing, for example tapping G in slow motion as the skier
passes each gate, and fine-tuned afterwards: drag a marker on the timeline, or
right-click it to move it to the current frame, renumber gates or delete it.

Use the course's real gate numbers (right-click the first gate → Set gate number): runs
are compared over the gates they have in common, so clips covering different parts of
the course still line up. The **Timing** panel shows each marker's split and elapsed
time, and the turn rhythm. **Compare runs** (Ctrl+R) lists the timed runs in the
video's folder, from the same session by default (date, discipline and place), with the
time lost to the fastest run at every gate. Both export CSV for Excel.

Athlete, date, discipline, place and run are guessed from the filename (e.g.
`Oslo 260908 SL Hugo A (4).MP4`) and can be corrected in the Timing panel.

## Side by side

**Timing → Side by side with...** (Ctrl+Shift+R) picks a second video, or tick two runs
in **Compare runs** and press **Side by side...**. The compare window plays both runs
on one clock, lined up at a moment they share:

- **Sync at**: a gate both runs have (the first common gate by default), start, finish,
  or the clips' first frames.
- **, / .** show B one frame earlier / later (Ctrl for 10 frames) to fine-tune the sync.
- **View**: side by side, over-under, or **overlay** (B half-transparent on top of A).
  In overlay, Alt+drag moves B and Alt+wheel scales it to line up the two camera views;
  the slider sets B's opacity.
- Space, J/K/L, arrows, Up/Down and Home (back to the sync point) work as in the main
  window; drawings from both runs are shown.

## Body tracking

**Analysis → Track skier** (T), then click the skier on a frame where they are clearly
visible. Tracking runs in the background (about 30-60 ms per frame, so 20-60 s for a
typical clip) while you keep working; the progress and a Cancel button are in the status
bar. The first time, the pose models (about 70 MB) are downloaded once.

- The skeleton is drawn on the video: left limbs blue, right limbs orange. Dashed,
  faint lines are joints the model is unsure of. **B** shows/hides it.
- The **Angles** panel shows knee and hip angles (left/right) and body lean over time,
  with the gates as dashed lines; click a graph to go to that moment. Gaps are frames
  where the joints weren't found reliably.
- Left/right legs are kept consistent from frame to frame. In side views the model
  can't really tell which leg is the left one, so for a whole clip "left" may be the
  right leg; both legs' curves are still correct relative to each other.
- Results are 2D angles in the image. They compare well between runs filmed from the
  same spot, not as absolute 3D joint angles.
- **Follow cam** (C, View → Follow skier): zooms in so the skier fills about half the
  view and keeps them centred while playing or stepping, on a smoothed camera path.
  The wheel still zooms; dragging the view, C or Ctrl+0 stops it. The compare window
  has **Follow skiers** for both runs, and video export can follow the skier too.
- The compare window shows both runs' skeletons when both clips are tracked.

## Ski path

On a tracked clip, **Analysis → Show ski path** (R) draws the line the skis take on the
snow (yellow, the midpoint of the boots).

- The camera motion (pan, tilt and zoom) is measured from the background, with the skier
  masked out, as a homography per frame, so the line stays fixed relative to the gates
  while the camera follows the skier. It is measured right after tracking (about 40 ms
  per frame); clips tracked with an older version measure it once when the ski path is
  first turned on.
- **Analysis → Ski path style**: **Trail** (the last 2 s, fading) or **Whole run** (the
  part already skied solid, the rest faint). The choice is remembered.
- Video export has a **Ski path** option, snapshots include it when it is on, and the
  compare window has **Ski paths** for both runs.
- Limits: the line breaks where the feet weren't found or a frame was too blurred to
  measure the camera. A camera that moves through space (rather than turning) causes
  parallax, so the line drifts slowly over long distances: compare lines within one
  section.

## Technique metrics and turns

Once a clip is tracked:

- **Inclination**: feet to centre of mass against vertical (peak toward the inside).
- **Angulation**: how much more the legs are inclined than the upper body (positive =
  angulated, around 0 = banking with the whole body in one line).
- **Inside / outside knee**: the inside leg is the one toward the lean, so this works
  even when the model mixes up left and right.
- **Turns** are found where the inclination changes side, or taken from your edge
  change markers (E) when the clip has at least two. The **Turns** tab (next to Timing)
  lists each turn and the averages for left and right turns; double-click a row to go
  there. The Angles graphs shade left turns blue and right turns orange.
- **Vertical** tool (8): drag along a gate pole or tree to tell the app where true
  vertical is when the camera is tilted. Add more references where the camera tilts
  differently; the angle changes smoothly between them.
- **Compare runs → Technique** compares the turn averages of tracked runs over the part
  of the course they all have.
- Analysis → Export metrics per frame / turns as CSV.

Peaks per turn ignore the 10 % most extreme frames, so a few bad detections don't
decide them. Inclination and angulation describe sideways lean: they are meaningful for
clips filmed from behind or in front; from the side they mostly show fore/aft. All
angles are 2D, in the image: compare runs filmed from the same spot.

## Sharing: video export and snapshots

- **File → Export video...** (Ctrl+E) writes an MP4 (H.264) with the skeleton and a
  caption (athlete, date, time, current turn, inclination and
  angulation) burned in, and optionally the ski path. Choose the part (loop region, first to last marker, or the
  whole clip), the speed (normal, half or quarter: slow motion that plays smoothly
  anywhere) and the size. About 45 ms per frame, so a 30 s clip takes about a minute.
- **File → Save snapshot...** (Ctrl+Shift+S) saves the frame on screen with its overlays
  as PNG or JPEG; **Copy snapshot** (Ctrl+Shift+C) puts it on the clipboard to paste
  into a message or document.

## Saved data

### GS and SL feedback

Open **Analysis > Feedback** or use **Feedback** in the toolbar. The panel can float as
a separate window. Confirm GS/SL, the view (front/rear, side, or mixed) and the whole
video or current loop under **More > Analysis options**. Track the skier, then use
**Quick review** for an offline summary of tracking, turn timing and review moments. E markers correct turn boundaries; G markers add
gate context. Side or mixed footage without confirmed turns uses short time windows.

**More > AI settings** accepts your own OpenAI API key (separate API billing) and a configurable
vision model, initially `gpt-6-astra`. Keys stay in memory unless you choose Windows
Credential Manager. **Get AI feedback** sends timestamped original images and the
course context you entered. Audio, athlete metadata, filenames and Garmin data are
excluded; images can still identify a person or location. Nothing uploads automatically.
Requests use `store=false`; this does not eliminate OpenAI abuse-monitoring retention.
Approximate cost appears before analysis; hover over it for image and request counts.

The Report tab highlights coaching suggestions and strengths, including individual
observations even when a recurring pattern cannot be established. Evidence links seek or loop the corresponding video. Findings have
observable evidence, a research explanation and a coaching cue to test. **More > Research and sources**
contains the studies, sample populations and limitations. The system does not infer
ski pressure, true 3D angles, injury risk or an overall technique score from 2D tracking.
Mixed-view observations remain tentative. A single incident is not a repeated priority.

Reports and setup are saved beside the video in `<video>.skianalys.feedback.json`,
separately from timing and tracking data. Changed inputs mark reports outdated.
Cancellation preserves completed batches; retry unchanged inputs to resume. A request
already sent can still incur API charges. Quick review never replaces a completed
AI report; use **More > Show AI results** to return to it. Saved reports remain readable
without internet access. Empty AI results explain why no coaching was produced and
include the offline review. Errors remain visible until settings change or you retry.

Feedback is experimental: independent racing-coach validation is still required.
See [the research and evaluation dossier](docs/FEEDBACK.md) for the evidence model,
validation protocol, implementation limits and reproducible offline checks.

Markers, run details and vertical references are saved automatically next to the video as
`<video name>.skianalys.json`; tracking results and camera motion as `<video name>.skianalys.pose.npz`. The video file itself is never changed. Keep the JSON
files with the videos when moving or backing them up.

## Garmin watch recordings

Open a video, then choose **File > Import Garmin session...** and select the original
FIT copied from the Alpine Training watch app. No separate converter is needed.
The first import asks who wears the watch; use the skier name shown in the Timing
panel. The default is remembered. **Skier...** in the Garmin panel changes the
default or the owner of an individual session.

When the original video's recording timestamp overlaps exactly one run belonging
to that skier, the app links it automatically and labels the alignment **Estimated
from camera time**. Clips can start halfway down the course. Multiple possible
runs, missing metadata, or a different skier require choosing the session/run.

The **Garmin** panel (also available in View) shows speed, heart rate, elevation,
recorded timestamps and GPS quality. Its tabs contain video-synchronized graphs
and an offline GPS track. Inspection is separate from numbered complete/incomplete
runs. Missing readings and sample gaps stay blank.

### Fine-tune synchronization

- **Offset** and the slider shift telemetry earlier/later. The slider adjusts
  up to ten seconds in 10 ms steps; the frame buttons use the current video's
  actual frame intervals. Ctrl+Z/Ctrl+Y undo/redo adjustments.
- For a clip filmed partway down, pause at a recognizable point, enter its
  **Run time**, then click **Match this frame**. Shift-click a graph or GPS point
  to choose a recorded sync point without moving the video. A normal graph/track
  click seeks the video if that point is visible in this clip.
- **Reset to automatic** uses the recording timestamp again when it is available.
- Under **Camera settings**, name different cameras and choose the timezone for
  timestamps without a UTC offset. Repeated daylight-saving times need an explicit
  first/second occurrence choice.
- After correcting a clip, **Use for camera** reuses that clock correction for
  other clips from that camera in this training session. Saved manual alignments
  remain unchanged. This needs an original recording timestamp.
- **Unlink** removes the Garmin association without changing timing markers or
  other video analysis.

Alignment is saved automatically in the video's existing sidecar. Originals and
normalized recordings live in the video folder's **.skianalys/garmin/** directory.
Keep that hidden directory with the videos when moving/backing up the project.
The app copies the FIT and never moves or alters the source file.

Matching uses embedded recording timestamps, not copied-file modification dates.
It is an initial estimate, and camera clocks can be wrong. Edited/shared videos
without capture metadata can still be aligned manually. Telemetry retains the
watch's native cadence (typically one sample per second); it is not per-frame
motion tracking.

This version uses USB/file transfer, not Bluetooth. Garmin measurements appear
beside the video; existing exported videos, snapshots and comparison views are
unchanged.
