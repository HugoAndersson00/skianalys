# GS and SL feedback: research, behaviour and evaluation

## Status and intended use

The feedback panel is implemented for single-run coaching review. It combines local
video evidence with optional OpenAI visual observations. It is **experimental**:
software tests do not establish the accuracy of coaching judgements. Independent
evaluation by two racing coaches has not been completed. Do not advertise the planned
90% observation-accuracy target as an achieved result.

## Scientific basis

The packaged dossier is `src/skianalys/core/feedback/knowledge.json`. It records each
paper's population, measurement method, finding, limitations, original link and
whether the available evidence was full text or abstract/publisher excerpts. The app
ships paraphrased summaries, rather than copies of copyrighted papers. The Research
tab presents the dossier offline; following a source link opens the original article.

The main research-to-feature mappings are:

| Research | What it supports | What it does not establish |
| --- | --- | --- |
| [Alhammoud et al., 2020](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.00056/full) | Distinct GS/SL leg movement timing and inside/outside roles | An optimal joint-angle template for an individual |
| [Delhaye et al., 2025](https://pubmed.ncbi.nlm.nih.gov/40534126/) | GS force modulation across turn and switch | Pressure or forces inferred from a skeleton |
| [Supej et al., 2011](https://pubmed.ncbi.nlm.nih.gov/20626704/) | SL energy-performance relationships in the studied section | A universal instruction to increase or reduce loading |
| [Falda-Buscaiot et al., 2017](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0176975) | Phase- and slope-dependent plantar loading | Pressure distribution from visible hip position |
| [Spoerri et al., 2018](https://pubmed.ncbi.nlm.nih.gov/29582711/) and [Delhaye et al., 2020](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.589257/full) | Interaction of entrance speed, energy and line strategy | The fastest line or time lost from uncalibrated images |
| [Reid et al., 2020](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.00025/full) | Contextual combinations of redirection, skidding and carving | Every skid is an error; spray proves poor carving |
| [Yoshida and Yuki, 2024](https://www.jstage.jst.go.jp/article/jrobomech/36/5/36_1243/_article/-char/en) | Coordinated movement in a steep GS gate section | Greater angulation is always better |
| [Supej et al., 2020](https://doi.org/10.3390/app10207288) | Potential coaching relevance of repeated asymmetries | Injury, weakness or limb dominance from video |
| [Zwoelfer et al., 2023](https://pubmed.ncbi.nlm.nih.gov/41868559/) and [Ostrek et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6806076/) | Need for visibility checks and system-specific validation | Published accuracy automatically applies to RTMPose |
| [Debertin et al., 2026](https://pubmed.ncbi.nlm.nih.gov/42493866/) | A whole-body organisation of technique dimensions | Instructor movement patterns are GS/SL racing norms |

The catalogue also has topics a coach looks at first: hands and pole plant, upper/lower
body separation, edge engagement at the top of the turn, stance width, balance on the
outside ski and SL gate clearing. Where a study applies it is cited. Otherwise the entry
is marked `"basis": "coaching practice"`, and the app says so instead of citing a paper.

Each finding's title, reason, cue and drill are written by the model for the skier in the
video. They are **coaching interpretations**, not interventions validated by these
papers. The catalogue's own cue and drill are used only when the model leaves one out.
Small samples, predominantly elite populations, historic equipment, course differences
and associations rather than causation limit generalisation. No universal angle
thresholds or composite technique score are used.

## Evidence and interpretation

The pure-Python feedback package owns contracts, quality checks, sampling, validation,
source selection, ranking and persistence. The UI owns playback navigation, user setup,
credentials and job lifecycle. The cloud adapter receives only the analysis context,
eligible local evidence, curated knowledge entries and selected images.

- Actual video presentation timestamps drive durations and sampling. A sample includes
  its frame index and original timestamp. The source video is not modified.
- Raw body coverage and interpolation are distinct. A confident interpolated point is
  not counted as a raw detection. Obvious shape discontinuities and very small bodies
  reduce geometric eligibility. These are conservative engineering heuristics, not a
  calibrated error model; plausible but incorrect tracking can still pass them. Long
  video-frame intervals also count as gaps even when both endpoint detections are good.
- Initial body-quality gates use 80% raw coverage, 90% usable geometry and no raw gap
  above 0.12 seconds for a Supported evidence label. Below 30% coverage or geometry,
  the sequence is Not assessable and is not sent to the cloud.
- Manual edge markers establish turn intervals. Without them, front/rear footage can
  supply estimated **body-transition** boundaries. Side or mixed footage uses short
  overlapping time windows. Partial first/last turns remain time windows. An automatic
  boundary is never described as a measured ski edge change or unloading event.
- A supplied vertical reference enables front/rear **projected** lean measures. The
  hip/trunk body reference is not measured COM. Side views can show projected knee
  included-angle percentiles: 180 degrees means straight, not zero flexion. Tracked
  legs A/B are not verified anatomical left/right or inside/outside labels.
- The view is confirmed for the selected range. With mixed footage the model reports
  a view for each observation, but findings remain Tentative; its own view prediction
  cannot upgrade the evidence to Supported. Split a clip into clearer ranges for more
  controlled analysis. This version does not reconstruct 3D motion or auto-calibrate
  the slope, camera or ski edges.
- The model is prompted as a race coach. It works through a GS or SL checklist and returns
  the two to five findings that matter most. Each finding has a kind (strength or
  improvement), a confidence (high, medium or low), a specific title, the observation,
  why it matters, a cue for the next run and a drill.
- Findings require an applicable knowledge entry and references to frames actually
  sampled in their batch. Measurement IDs must exist. All of the model's prose is
  rejected if it contains a quantity with a unit (degrees, percent, speed, seconds,
  distance, newtons, kilograms), injury or medical terms, 3D claims or centre of mass.
  Ordinary coaching language such as "pressure the outside ski" or "more edge angle"
  is accepted. Research explanations and citations come from the local catalogue.
  These checks constrain output but cannot prove the truth of a visual observation.
- A finding is Supported only when the model's confidence is high and every referenced
  sequence has Supported body evidence. Otherwise it is Tentative. Inside/outside-leg
  interpretations and mixed views stay Tentative. Rhythm findings require manual
  turn boundaries. Gate-line observations require marked gates and visible skis.
  Asymmetry requires a fixed view, explicit comparable-turn confirmation and multiple
  complete turns on both screen sides.
- Batches cover different segments of one run, so a later batch's finding with the same
  topic and kind as an earlier one is merged into it: one finding citing both, keeping
  the earlier ID and the higher-confidence description. Supported only if both were.
- After the image batches, one text-only request writes the coach's summary from the
  accepted findings: an overall read, up to three priorities in the order to work on
  them, strengths and a plan for the next run. It may cite only accepted finding IDs of
  the right kind; summary text with invented quantities is dropped.
- Without a summary, priorities fall back to findings repeated in at least three
  non-overlapping sequences, ranked by evidence quality, recurrence and catalogue
  priority. Overlapping time windows count once.

## Cloud, cancellation and saved data

The OpenAI adapter uses `responses.create`, a strict JSON schema derived from Pydantic, no tools,
`store=false`, medium reasoning for supported GPT models, an 8,000-token output limit
per image batch (3,000 for the summary) and no automatic retries. Incomplete responses are checked before JSON parsing and
produce a persistent, actionable error. Default model:
`gpt-6-astra`; a different accessible vision model can be entered in settings. Model
availability and cost depend on the user's account. See the official [vision guide](https://developers.openai.com/api/docs/guides/images-vision),
[structured output guide](https://developers.openai.com/api/docs/guides/structured-outputs)
and [data controls](https://developers.openai.com/api/docs/guides/your-data).

Requests run sequentially in batches of up to four sequences: twelve chronological
samples per sequence plus a wider context image. Samples are padded skier crops down
to at most 768 pixels on the long side; context images are at most 1280 pixels. Small
originals are not enlarged for analysis. JPEGs contain no source filenames or metadata.
Audio, run identity metadata and Garmin readings are not sent. Images and voluntarily
entered context can themselves reveal a person or location. The final summary request
sends only the discipline, course notes and accepted findings as text.

The displayed estimate uses the default model's documented USD 10/M input and USD 50/M
output rates, or Luna USD 0.10/M input and USD 0.50/M output, checked on 26 October 2026, a generous image/text allowance, and maximum
output allocation, including the summary request. It is an estimate, not a spending cap; actual image tokens, reasoning,
caching and future prices can differ. Custom-model rates are not guessed. Token usage
and the actual returned model are recorded in reports. Responses are not intentionally
persisted at the provider, but abuse monitoring and other documented exceptions can
retain content. There is no claim of zero data retention.

The cancellable async request runs inside a QThread. Cancellation interrupts pending
HTTP work and prevents subsequent batches; already submitted requests may incur costs.
Each completed batch is checkpointed. A report stays partial until its summary exists.
Retry unchanged inputs resumes a partial report without requesting completed batches
again; when only the summary failed, the retry sends just the summary request. Changing inputs discards eligibility for
that checkpoint and marks the previous report outdated. A previous completed report
is kept separately from a partial attempt. No API call is made when opening a report,
changing context, viewing evidence or running tests.

`<video>.skianalys.feedback.json` stores context, the latest report and an optional partial
checkpoint through an atomic file replacement. It does not migrate the existing timing
or pose files. An input fingerprint covers video size/mtime, timestamps, tracking,
edge/gate markers, vertical references, context, requested model and analysis/prompt/
catalogue versions. Athlete identity and Garmin data are deliberately excluded.
Deliberately replacing a video while preserving both size and mtime is outside this
fingerprint's guarantees. Corrupt or newer feedback files are left untouched; rename
them to enable a fresh save. Playback and local evidence remain available.

Keys are held in memory unless the user opts into Windows Credential Manager. The app
uses its Windows vault backend explicitly and never falls back to a plaintext keyring.
No key is stored in QSettings, a sidecar, or a diagnostic error message.

## Reproducible software verification

```powershell
.\.venv\Scripts\python -m pytest tests/test_feedback.py tests/test_feedback_ui.py
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check .
.\build.ps1
```

Tests exercise timestamp sampling, phase provenance, tracking gaps, unknown views,
projection eligibility, bad citations and references, repeated-priority selection,
saved ranges, stale callbacks, cancellation, partial failures, SDK request construction,
HTML escaping and persistence. A real OpenAI SDK call is routed to an HTTP mock to test
wire compatibility without network traffic or charges. Packaging self-test checks
catalogue loading, schemas, JPEG encoding and SDK/vault imports without reading a key.

## Independent coach evaluation protocol (pending)

1. Choose at least twelve clips: six GS and six SL, covering front/rear, side and mixed
   views, different terrain and skill levels, and challenging visibility. Include
   footage from this repository's local `media` folder where consent permits review.
2. Assign three GS and three SL clips to calibration and the remaining six to a held-out
   set before adjusting any rule or prompt. Record camera view, terrain and gate-pattern
   context, including SL combinations. Freeze model, prompt, catalogue and software version.
3. Generate and retain each report using the same declared settings. Keep incomplete
   reports, suppressed findings and abstentions in the evaluation log. Do not count an
   abstention as a correct observation or score only favourable examples.
4. Have two racing coaches independently review every displayed observation against the
   original sequence. Record observation accuracy, research applicability, cue usefulness
   and any misleading certainty. Do not show one coach the other's ratings first.
5. Use a CSV with columns `clip_id,split,discipline,view,finding_id,assessment,coach_id,
   observation_accurate,explanation_supported,cue_useful,notes`. Use yes/no/uncertain for
   the three ratings. Record clips with no findings separately, with reasons.
6. Calculate Supported-observation precision as the fraction accepted as accurate by
   **both** coaches. Report counts, disagreement and abstention rates, split by discipline
   and view; also report held-out results separately. Require at least 90% precision,
   traceable evidence for every priority, and zero fabricated force or 3D measurements.
   A clip set with no Supported observations cannot pass by vacuous accuracy.
7. If a category fails, suppress or downgrade it and repeat on new held-out footage.
   Do not use an LLM to stand in for the two independent coaches. The benchmark is an
   initial release criterion, not proof of general validity or future model stability.

Reference-run comparison, automatic 3D reconstruction, injury assessment, an overall
technique score and conversational coaching chat are outside this implementation.
