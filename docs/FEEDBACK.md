# GS and SL feedback: measurement, biomechanics and AI coaching

## Status

The feedback panel coaches a single run from its video. It has three layers:

1. **Measure.** The app measures every turn, phase by phase, from the 2D skeleton
   (`core/feedback/biomech/`).
2. **Interpret.** Biomechanics rules and a knowledge base turn the measurements into
   ranked faults and strengths. This is the offline **Measured review**.
3. **Coach.** One optional AI request checks those findings on key frames, adds what the
   skeleton cannot see and writes the final coaching (`core/feedback/coach.py`).

Every report gives two or three things to work on and one or two strengths. Measurements
are image projections and the thresholds are coaching heuristics, set by judgement and
checked on team footage. They are not validated norms, so check findings against the video.
Independent evaluation by racing coaches is still pending (protocol below).

## 1. Measurement

### Turns and phases

- **Turns.** A turn runs from one edge change to the next. Edge changes come from the
  clip's edge markers (E) when there are at least two in the range. Otherwise they come
  from the inclination's sign changes (`core/analysis/turns.py`).
- **Phases.** The apex is the frame of peak inclination. The steering phase spans 15% of
  the turn on each side of it, but does not start before the inclination reaches half its
  peak. Initiation comes before steering and completion after it. The transition is
  ±0.15 s around the edge change that ends the turn (`biomech/phases.py`).

### Camera view per turn

Training footage changes view as the skier passes, so the view is decided per turn
(`biomech/views.py`). Two cues are used:

- **Lean swing.** Lateral lean only shows from the front or rear. There the turn's peak
  inclination exceeds 25°; from the side it stays under 15°.
- **Shoulder width.** The shoulder width relative to torso length (above 0.55 frontal,
  below 0.45 side) confirms the view. Upper-body rotation also narrows it, so it never
  decides the view on its own.

The pose model reports a face from behind as well, so the face is not a cue. The view can
be overridden for the whole selection (Front or rear / Side).

### Features (`biomech/features.py`)

Each feature declares the views that can show it, and a value outside those views is not
used. From the front the knees flex toward the camera, so knee angles and fore-aft
position are side-view only. Turns with less than 50% reliable body detections keep only
their duration. Inside/outside follow the lean, so the pose model's left/right labels are
never trusted.

| Feature | Views | Meaning |
| --- | --- | --- |
| Peak inclination, apex timing, inclination at a third of the turn | frontal/oblique | Edge-angle build-up and its timing |
| Angulation at apex / in completion, angulation retention | frontal/oblique | Edge angle from angulation, and whether it is held relative to inclination while the turn is loaded |
| Shoulder tilt / inclination | frontal/oblique | Shoulders banking with the legs |
| Inside/outside leg length | frontal/oblique | Long leg / short leg |
| Stance width | frontal/oblique | Hip widths between the ankles |
| Edge change rate, leg length change in transition | frontal/oblique | Speed and type of release (extension vs flexion/retraction) |
| Inside/outside hand height, hand width, hand motion | frontal/oblique | Hand carriage relative to the trunk |
| Separation index | frontal/oblique | Upper-body lean spread over leg lean spread |
| Fore-aft hip position, knee angle, shank angle | side | Back seat, flexion, ankle flexion |

Run summaries give each feature's mean and spread, and the left- and right-leaning means
for symmetry.

## 2. Biomechanics knowledge and rules

`core/feedback/biomechanics.json` holds 15 technical elements:

- edge build-up and pressure timing;
- angulation;
- angulation retention;
- upper/lower body separation;
- long leg/short leg;
- stance;
- release and edge change;
- hands and arms;
- rhythm;
- symmetry;
- fore-aft and ankle flexion;
- pole touch;
- carving vs skidding;
- gate clearing (SL);
- line.

Each element states:

- the mechanical principle;
- its GS and SL specifics;
- the fault (mechanism, then effect on the ski and on time);
- the strength;
- likely causes (other elements);
- a cue, a drill and a progression;
- what to look for in frames;
- the cited studies, from the research dossier in `knowledge.json`, or "coaching practice"
  where no study applies;
- its measurement rules.

The last four elements have no measurement rules; the AI judges them from the frames.

### How the rules score (`biomech/rules.py`)

- **Scores.** Each rule scores the element 0–1 between a "bad" and a "good" value:
  per turn, as a range, as turn-to-turn spread, or as a left/right difference.
  Discipline-specific values override the defaults. An element's score is its weakest
  rule's.
- **Faults and strengths.** A score below 0.45 is a fault, and from 0.75 a strength.
  Ranking weighs the score, the element's weight and how many turns were measured.
- **Root causes.** A fault whose cause is also a fault is marked as a symptom, and its
  cause is ranked up.
- **Side differences.** A side difference is attributed to the element its measurement
  belongs to. For example, an inside hand that drops only in right-leaning turns becomes
  "Inside hand drops in right-leaning turns" when that side is itself in the fault range,
  or "…weaker in left-leaning turns" when both sides are acceptable.
- **Minimum content.** There are always three fault candidates and two strength
  candidates. When nothing is clearly wrong or right, the weakest or strongest elements
  fill in as *relative* items. These are worded as room to improve and never claim a
  fault.

## 3. AI coaching (`core/feedback/coach.py`)

### The request

- **One request per run** with a strict JSON schema, `store=false`, no tools and no
  automatic retries. The default model is `gpt-6-luna`.
- **Frames.**
  - Up to eight turns, the candidates' evidence turns first.
  - Each turn gets three skier crops (mid-initiation, apex, mid-completion, up to 768 px).
  - Two wide context images (up to 1280 px).
- **Text.** The measured turns, the run summary, the candidates (F1–F3, S1–S2), the
  relevant knowledge elements, and the course notes.

### What the AI is asked to do

1. Decide whether the skier faces toward or away from the camera, so screen sides become
   the athlete's own (from the front, screen left is the athlete's right).
2. Confirm, adjust or reject each candidate against the frames, with a reason.
3. Add visual-only findings, with confidence capped at medium.
4. Coach root causes first.
5. Write the summary, 2–3 things to work on and 1–2 strengths (the schema enforces both
   counts), and a next-run focus.

### Checks before display

- **Known elements only.** Items naming an unknown element are dropped, and turn numbers
  that don't exist are removed.
- **Numbers.** Any number with a unit must match a measurement of the same kind of unit
  (degrees, %, torso lengths, seconds…). Otherwise its sentence is removed and the item's
  confidence lowered. Sentences with medical or injury claims are removed.
- **Filling in.** Measured items fill in if the checked output falls short.

The AI report is stored next to the measured review, which stays available offline. On
two team SL clips a run used about 14–19k input and 3k output tokens.

## Privacy, cost and storage

- **Privacy.** Key frames, measurements and course context are sent only when the user
  clicks **Get AI coaching**. Audio, athlete metadata, filenames and Garmin data are
  excluded, but images can still identify a person or place. Keys stay in memory unless
  the user opts into Windows Credential Manager, and they are never written to QSettings
  or a sidecar.
- **Estimate.** The displayed estimate is generous (1,200 tokens per image, 6,000 text
  tokens, maximum output). It is not a spending cap.
- **Storage.**
  - `<video>.skianalys.feedback.json` (schema version 2) stores the setup, the per-turn
    measurements, the measured review and the AI coaching. It is replaced atomically.
  - A version 1 file (the earlier image-batch analysis) keeps its setup and is measured
    again.
  - Corrupt or newer files are left untouched.
  - An input fingerprint (video size and mtime, timestamps, tracking, markers, vertical
    references, setup, model and analysis/prompt/knowledge versions) marks reports
    outdated when inputs change.

## Verification

```powershell
.\.venv\Scripts\python -m pytest tests/test_biomech.py tests/test_coach.py tests/test_feedback.py tests/test_feedback_ui.py
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check .
.\build.ps1
```

The tests cover:

- views, phases and feature signs on synthetic skiers with known geometry;
- the rules' guarantees (always things to work on and strengths, one-sided faults, root
  causes, relative wording);
- key-frame selection;
- the number and medical checks;
- the athlete-side mapping;
- storage and migration;
- stale callbacks and cancellation;
- HTML escaping;
- the panel workflow, with a mocked AI;
- the exact request shape, through a real OpenAI SDK client on an HTTP mock (no network
  or charges).

The packaging self-test checks that the knowledge base and schemas load, without reading
a key.

## Limits

- **2D projection.** Camera height, zoom and perspective change apparent angles.
  Comparisons within a clip, and left vs right, are more reliable than absolute values.
- **Sides.** Measured sides are screen sides. Only the AI maps them to the athlete's own
  sides.
- **Visual-only aspects.** Skis, edges, poles and gates are not in the skeleton, and small
  or blurred skiers limit what the AI can see.
- **Fore-aft balance** needs side-view turns.
- **Rhythm** depends on the course; judge it in comparable sections.
- **Out of scope:** 3D reconstruction, force or pressure estimates, injury assessment and
  an overall technique score.

## Independent coach evaluation protocol (pending)

1. **Clips.** Choose at least twelve clips: six GS and six SL, covering front, rear,
   side and changing views, different terrain and skill levels, and difficult visibility.
2. **Calibration.** Use three GS and three SL clips to calibrate thresholds and prompts,
   and keep the other six held out. Record the camera view, terrain and gate-pattern
   context. Freeze the model, prompt, knowledge base and software version before scoring
   the held-out clips.
3. **Reviews.** Two racing coaches independently review every displayed item (measured
   and AI) against the video and rate three things:
   - observation accuracy;
   - biomechanical explanation;
   - cue usefulness.
4. **Results.** Report precision per discipline and view, disagreement between the
   coaches, and how often the AI rejected measured candidates. Require at least 90% of
   high-confidence items to be accepted by both coaches. If a category fails, adjust it
   and repeat on new held-out footage.
