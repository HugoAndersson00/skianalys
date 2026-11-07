"""Help → User guide: how to use the app, in a window that can stay open alongside it."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QTextBrowser, QVBoxLayout, QWidget

SECTIONS = [
    ("start", "Getting started"),
    ("play", "Watching and stepping"),
    ("draw", "Drawing (telestrator)"),
    ("timing", "Timing: gates and splits"),
    ("garmin", "Garmin recordings and synchronization"),
    ("compare", "Comparing runs"),
    ("side", "Side by side"),
    ("tracking", "Body tracking"),
    ("follow", "Follow cam"),
    ("skipath", "Ski path"),
    ("metrics", "Technique metrics and turns"),
    ("feedback", "GS and SL feedback"),
    ("share", "Sharing: export and snapshots"),
    ("window", "The window: panels and theme"),
    ("keys", "All keyboard shortcuts"),
    ("files", "Files and saving"),
    ("tips", "Tips for good results"),
]

KEYS = [
    ("Files", [
        ("Ctrl+O", "Open a video (or drag it onto the window; File → Open recent)"),
        ("Ctrl+W", "Close the video, back to the start page"),
        ("Ctrl+E", "Export video"),
        ("Ctrl+Shift+S / Ctrl+Shift+C", "Save snapshot / copy snapshot to the clipboard"),
    ]),
    ("Playback", [
        ("Space", "Play / pause"),
        ("L / K / J", "Play forward / pause / play backwards (press again: faster)"),
        ("Up / Down", "Faster / slower (0.05× to 2×)"),
        ("Right / Left", "Next / previous frame (Shift: 10 frames)"),
        ("Home / End", "First / last frame"),
        ("I / O / P / X", "Loop in point / out point / loop on-off / clear loop"),
    ]),
    ("View", [
        ("Mouse wheel", "Zoom around the pointer (Ctrl+Plus / Ctrl+Minus: around the centre)"),
        ("Drag", "Pan while zoomed in (middle button always)"),
        ("Ctrl+0 or double-click", "Fit to window"),
        ("F11", "Fullscreen on / off (Esc also leaves it)"),
        ("C", "Follow cam on / off"),
        ("B", "Show / hide the skeleton"),
        ("F1", "This guide"),
    ]),
    ("Drawing", [
        ("1-8", "Select, Line, Arrow, Angle, Circle, Freehand, Text, Vertical reference"),
        ("Shift (while drawing)", "Snap lines and arrows to 45°"),
        ("Esc", "Cancel the drawing in progress, deselect, back to Select, or leave fullscreen"),
        ("Delete", "Delete the selected drawing (else the markers on this frame)"),
        ("Ctrl+Z / Ctrl+Y", "Undo / redo"),
    ]),
    ("Timing", [
        ("S / G / F", "Start / gate (numbered automatically) / finish"),
        ("E", "Edge change"),
        ("M", "Free mark"),
        ("Ctrl+Left / Ctrl+Right", "Previous / next marker"),
        ("Ctrl+R", "Compare runs"),
        ("Ctrl+Shift+R", "Side by side: two videos, played on their own or in sync"),
    ]),
    ("Analysis", [
        ("T", "Track the skier (then click them)"),
        ("R", "Ski path on / off"),
    ]),
    ("Side by side", [
        ("S", "Sync the videos at the frames they show"),
        (", / .", "Show run B one frame earlier / later (Ctrl: 10 frames)"),
        ("Home", "Back to the sync point"),
        ("B", "Skeletons on / off (both videos, and B's in the overlay)"),
        ("C", "Follow both skiers"),
        ("X", "Overlay: B's whole frame on / off, to check that the gates line up"),
        ("F11", "Fullscreen: only the videos and the shared controls (any view, overlay too)"),
        ("Esc", "Cancel pinning gates, or leave fullscreen"),
        ("Ctrl+W", "Close side by side, back to the single video"),
    ]),
]  # fmt: skip

BODY = """
<h2 id="start">Getting started</h2>
<p>The start page lists your <b>recent videos</b> with what they contain (athlete, gates,
whether they are tracked): click one to open it. Or press <b>Open video</b> (Ctrl+O), or drag
the file onto the window. <b>Ctrl+W</b> closes the video and goes back to the start page.
The athlete, date, discipline and place are guessed from the file name (for example
<i>Oslo 260908 SL Hugo A (4).MP4</i>) and shown in the <b>Timing</b> panel, where you can
correct them.</p>
<p>The <b>toolbar</b> at the top has the main features: Track skier, Skeleton, Ski path,
Follow, Compare runs, Side by side, Snapshot and Export video. Hold the mouse over a button
to see what it does and its key. The buttons under the video step, play and jump to the
first or last frame; the time and frame number are next to them.</p>
<p>A typical session: watch the run in slow motion, mark the gates, track the skier, look at
the angles and turns, compare with team mates, and share a clip or a snapshot.</p>

<h2 id="play">Watching and stepping</h2>
<ul>
<li><b>Space</b> plays and pauses; <b>Right/Left</b> steps one frame (Shift: 10).</li>
<li><b>Slow motion</b>: the speed box or <b>Up/Down</b>, down to 0.05×. <b>J/K/L</b> work as in
video editors: J plays backwards, K pauses, L plays forward; press J or L again to go faster.</li>
<li><b>Loop a turn</b>: <b>I</b> at the start, <b>O</b> at the end; <b>P</b> switches the loop on or
off and <b>X</b> clears it.</li>
<li><b>Zoom</b> with the mouse wheel and drag to pan; double-click or <b>Ctrl+0</b> fits the
video again. Click or drag on the timeline to jump.</li>
<li><b>Fullscreen</b>: <b>F11</b> or the button right of the speed box shows only the video and
its controls. All the keys still work. F11 or <b>Esc</b> brings the panels back as they were;
so does opening another video or side by side.</li>
</ul>

<h2 id="draw">Drawing (telestrator)</h2>
<p>Pause on the moment you want to explain and draw on it. Pick a tool with keys <b>1-8</b>
or the tool strip left of the video: <b>Line</b>, <b>Arrow</b> (Shift snaps to 45°),
<b>Angle</b> (click the first point, the vertex, then the second point, e.g. hip → knee →
ankle; the angle is shown in degrees), <b>Circle</b> (drag from the centre), <b>Freehand</b>
and <b>Text</b>. The two buttons at the bottom of the strip choose the colour and the line
width.</p>
<p>Drawings work like a TV analyst's pen: <b>they disappear as soon as the video moves on</b>
(play, step or scrub) and don't come back on replays. To keep a drawn frame, take a
<b>snapshot</b> first (Ctrl+Shift+C copies it; Ctrl+Shift+S saves it).</p>
<p>With <b>Select</b> (1) you can move a drawing, drag its white handles to reshape it, and
right-click it to change its colour, edit its text or delete it. Ctrl+Z undoes.</p>
<p>The <b>Vertical</b> tool (8) is different: drag it along a gate pole or a tree to tell the
app where true vertical is when the camera is tilted. Vertical references are kept and
saved, because the technique metrics are measured against them.</p>

<h2 id="timing">Timing: gates and splits</h2>
<ol>
<li>Slow the video down (e.g. 0.25×) and tap <b>G</b> each time the skier passes a gate,
<b>E</b> at each edge change, <b>S</b> at the start and <b>F</b> at the finish. You can also
mark on a paused frame, or with the <b>Start / Gate / Finish / Edge / Mark</b> buttons in the
Timing panel. Each marker is confirmed briefly at the bottom of the video.</li>
<li>Gates are numbered 1, 2, 3... automatically. Most clips show only part of the course:
right-click the first gate → <b>Set gate number...</b> and enter the course number (e.g. 5);
the following gates are renumbered.</li>
<li>Fine-tune a marker by dragging it on the timeline, or step to the right frame and
right-click it → <b>Move to this frame</b>. <b>Ctrl+Left/Right</b> jumps between markers.</li>
</ol>
<p>The <b>Timing</b> panel shows every marker with its split (time since the previous
gate), the elapsed time, the turn rhythm (time between edge changes) and the total.
Double-click a row to go there. <b>Export CSV</b> opens in Excel.</p>

<h2 id="compare">Comparing runs</h2>
<p><b>Timing → Compare runs</b> (Ctrl+R) lists the timed runs in the video's folder, from the
same session by default (same date, discipline and place). Tick the runs to compare.</p>
<ul>
<li><b>Times</b>: runs are compared over the gates they all have, so clips covering different
parts of the course still line up. Green is the best time at each gate, red shows time lost.
Switch between time from the first common gate and time per section.</li>
<li><b>Technique</b>: the turn averages (see Technique metrics) of the tracked runs, over the
same common section.</li>
</ul>

<h2 id="side">Side by side</h2>
<p>Press <b>Side by side</b> (Ctrl+Shift+R) for two video slots, A and B, in the same window:
the open video goes in A. Drop a video on a slot or press its <b>Open video...</b>; dropping two
videos on the window opens them side by side straight away. You can also tick two runs in
Compare runs and press <b>Side by side...</b>. <b>Close side by side</b> (Ctrl+W) goes back to
the single video, with its panels as they were.</p>
<ul>
<li>Each video has its <b>own timeline and controls</b> under it: play, step or scrub it on its
own, e.g. to find the frame where each skier passes the same gate.</li>
<li><b>Sync</b> (S) lines the videos up at the frames they show. The shared controls at the
bottom (and Space, the arrow keys, J / K / L) then play and step both on one clock.</li>
<li><b>at</b>: sync at a gate both runs have (the first one by default), the start, the finish,
or the clips' first frames instead. <b>,</b> and <b>.</b> move B one frame (Ctrl: 10) to
fine-tune.</li>
<li>Moved one video on its own after syncing? Press Sync again to keep the new frames together,
or use the shared controls: that video stays put and the other one lines up with it.</li>
<li><b>View</b>: side by side, over-under, or <b>overlay</b>: run B on top of run A with
the <b>gates lined up</b>, frame by frame, even though both cameras pan and zoom.</li>
</ul>
<p><b>Overlay</b> works best when both runs were filmed from the same spot. Choose it after
syncing (at a gate both skiers pass): the app first measures how each camera moved, then
matches B's slope against A's in every frame, with the skiers left out. This runs in the
background (about a minute or two for a run) and is saved next to video A, so it is
instant the next time. The status next to the buttons says how well the gates line up
(<i>Gates locked ±0.8 px</i>), or where they are only estimated.</p>
<ul>
<li><b>Ghost skier</b> (the default) puts B's skier, cut out of B's video, on A's video.
It needs B to be tracked (T). <b>See-through</b> lays B's whole picture over A; the slider
sets how solid B is.</li>
<li><b>X</b> shows B's whole frame solid and back: the gates should not move. Gate bases
line up best; if the camera stood a little to the side in one run, pole tops and things
close to the camera can be a few pixels off.</li>
<li><b>Pin gates</b> lines the runs up by hand, when the automatic matching fails (heavy
spray, fog, or a very different framing): click a gate base in A, then the same point in
B, for two or more gates (four or more are best; right-click takes the last point back),
then press Pin gates again. Pins can be added at several moments; the rest is still matched
automatically. Esc cancels. The arrow next to the button clears the pins or lines up again.
Moving the sync by more than a quarter second lines the runs up again.</li>
<li><b>Fullscreen</b> (F11, or the button at the right of the shared controls) shows
only the videos with the shared timeline and controls, in any view, the overlay too.
F11 or Esc leaves it.</li>
<li><b>Skeletons</b> (B) shows or hides both skiers' skeletons, in every view including the
overlay. <b>Follow skiers</b> works as in the main window.</li>
</ul>

<h2 id="tracking">Body tracking</h2>
<p>Press <b>T</b> (Analysis → Track skier) and click the skier on a frame where they are clearly
visible. Tracking runs in the background (roughly 20-60 seconds for a clip; the progress
and a Cancel button are in the status bar) while you keep working.</p>
<p>The skeleton is drawn on the video: <span style="color:#29b6f6"><b>left limbs blue</b></span>,
<span style="color:#ff7043"><b>right limbs orange</b></span>; dashed, faint lines are joints the
model is unsure of. <b>B</b> shows or hides it. It gets finer when the skier is small on
screen. The <b>Angles</b> panel under the video shows the measurements over time; click a
graph to go to that moment.</p>
<p>In side views the model can't really tell which leg is the left one: the app keeps the
legs consistent, but for a whole clip "left" may be the right leg.</p>

<h2 id="follow">Follow cam</h2>
<p>On a tracked clip, press <b>C</b> (View → Follow skier): the view zooms in so the skier fills
about half of it and keeps them centred while playing or stepping, on a smoothed path. The
mouse wheel still zooms. Dragging the view, <b>C</b> again or <b>Ctrl+0</b> stops it. The
side by side view has <b>Follow skiers</b>, and video export can follow the skier too.</p>

<h2 id="skipath">Ski path</h2>
<p>On a tracked clip, press <b>R</b> (Analysis → Show ski path) to see the line the skis take
on the snow, in <span style="color:#d4a800"><b>yellow</b></span>. The app measures how the
camera pans, tilts and zooms and draws the line on the snow, not on the screen, so it stays
put relative to the gates while the camera follows the skier. Analysis → Ski path style
switches between a <b>Trail</b> (the last 2 seconds, fading) and the <b>Whole run</b> (the
part already skied solid, the rest faint). It is in video export and snapshots too, and the
side by side view has <b>Ski paths</b> for both runs.</p>
<p>Clips tracked with an older version measure the camera motion first, once (about a minute
for a typical clip; the progress is in the status bar). The line is the midpoint of the boots, so it
breaks where the feet weren't found or a frame was too blurred to measure the camera. When
the camera itself moves through space (not just turning on a tripod or in the hand), the
line drifts slowly: use it to compare lines within one section, not over a whole course.</p>

<h2 id="metrics">Technique metrics and turns</h2>
<ul>
<li><b>Inclination</b>: the line from the feet to the centre of mass against vertical: how far
the skier leans into the turn.</li>
<li><b>Angulation</b>: how much more the legs lean than the upper body. Positive is
angulated; around 0 means banking with the whole body in one line.</li>
<li><b>Upper body</b>: the lean of hips → shoulders.</li>
<li><b>Inside / outside knee</b>: knee angles (180° = straight). The inside leg is the one
toward the lean, so this works even when left and right are mixed up.</li>
<li><b>Hips</b>: hip angles, left and right.</li>
</ul>
<p><b>Turns</b> are found where the inclination changes side, or taken from your edge change
markers (E) when the clip has at least two. In the graphs, left turns are shaded blue and
right turns orange. The <b>Turns</b> tab (next to Timing) lists every turn with its duration,
peak inclination and angulation, most bent knees, and when in the turn the inclination
peaks, plus averages for left and right turns, so asymmetries stand out. Double-click a
turn to go there. <b>Analysis → Export</b> saves the metrics per frame or per turn as CSV.</p>


<h2 id="garmin">Garmin recordings and synchronization</h2>
<p>Open a video, then choose <b>File &gt; Import Garmin session...</b> and select the
original FIT from the Alpine Training watch app. The first import asks for the watch
wearer's name; use the skier name in the Timing panel. <b>Skier...</b> changes the default
or a session's owner.</p>
<p>The <b>Garmin</b> panel links a run automatically when the camera recording time
overlaps exactly one imported run for that skier. It says <i>Estimated from camera time</i>.
A video can begin anywhere in the run. Choose the session and run yourself when the
timestamp is missing, no run matches, or several runs overlap. Inspection is listed
separately; incomplete runs remain available.</p>
<ul>
<li>The panel shows speed, heart rate, elevation and GPS quality. Graphs and the offline
GPS track follow the displayed frame. Missing values and recording gaps remain blank.</li>
<li>Use <b>Offset</b>, the fine slider or the frame buttons to adjust alignment.
Ctrl+Z/Ctrl+Y undo/redo adjustments. A negative offset means the clip begins partway
through the run.</li>
<li>For a recognizable frame, enter the matching <b>Run time</b> and click <b>Match this
frame</b>. Shift-click a graph or GPS point to select a recorded sync point without
moving the video. A normal click seeks to that point when it is visible in the clip.</li>
<li><b>Camera settings</b> lets you name cameras and choose a timezone for timestamps
without an offset. Repeated daylight-saving clock times need a first/second occurrence choice.</li>
<li><b>Use for camera</b> applies a corrected clock offset to other clips from that camera
in this training session. Other manually adjusted clips keep their offsets.
<b>Reset to automatic</b> returns to the timestamp estimate when available.</li>
<li><b>Unlink</b> removes only the Garmin association. Timing markers, tracking and drawings
remain independent. Alignment saves with the video's sidecar.</li>
</ul>
<p>Keep the hidden <b>.skianalys/garmin/</b> folder with the videos when moving/backing up
the project. It contains copied originals and the session library. The source FIT is
never moved or modified. Filesystem modification dates are not used for matching.
This version imports saved FIT files; it does not transfer over Bluetooth or add
Garmin captions to shared videos.</p>

<h2 id="share">Sharing: export and snapshots</h2>
<ul>
<li><b>File → Export video...</b> (Ctrl+E): an MP4 with the skeleton and a caption (athlete,
date, time, turn, inclination, angulation). Choose the part (loop region, first to last
marker, or whole clip), the speed (normal, half, quarter: slow motion that plays smoothly
everywhere), the size, whether the camera should follow the skier and whether to show
the ski path.</li>
<li><b>Snapshots</b>: <b>Ctrl+Shift+C</b> copies the frame on screen, with your drawings, the
skeleton, the ski path and the caption, to paste into a chat or a document;
<b>Ctrl+Shift+S</b> saves it as PNG or JPEG.</li>
</ul>

<h2 id="window">The window: panels and theme</h2>
<ul>
<li>The <b>Timing</b>, <b>Turns</b> and <b>Angles</b> panels can be resized, moved (drag the
title) or closed; the <b>View</b> menu shows them again. The layout is remembered.
<b>View → Reset panel layout</b> puts everything back.</li>
<li><b>View → Dark theme</b> switches between the dark look (the default: the video stands
out and the screen is easier to read outdoors) and a light one.</li>
<li>Instructions and confirmations appear on the video itself, for example
<i>Click the skier</i> while choosing whom to track. Other messages are in the status bar at
the bottom, with the clip's format on the right.</li>
</ul>

<h2 id="keys">All keyboard shortcuts</h2>
{keys}

<h2 id="feedback">GS and SL feedback</h2>
<p><b>Analysis &gt; Feedback</b> or the toolbar's <b>Feedback</b> button opens a panel
that can also float as a separate window. Confirm GS or SL. The camera view is detected
per turn (<b>Auto</b>); choose Front or rear, or Side, only to override it. Range and
optional course context (pitch, snow, gate pattern) are under
<b>More &gt; Analysis options</b>.</p>
<p>Track the skier first. The app then measures every turn from edge change to edge change,
phase by phase (initiation, apex, completion, transition): inclination and apex timing,
angulation and how it is held, shoulder tilt, inside/outside leg length, stance width,
the type and speed of the release, hand position and upper/lower body separation, and
from the side, fore-aft position and ankle flexion. Each measurement is only used in
views that can show it. E markers correct the turn boundaries.</p>
<p><b>Measured review</b> works offline: biomechanics rules turn the measurements into
two or three things to work on and one or two strengths, each with the measured numbers,
the turns that show it, the mechanism and its effect on the ski, a focus cue, a drill and
a progression. Side differences are attributed to the element they concern, and likely
root causes are ranked above their symptoms. When nothing is clearly wrong, the weakest
area is shown as room to improve, never as a fault.</p>
<p><b>Get AI coaching</b> sends key frames (three per turn for up to eight turns, plus two
wide images), the measurements and your course context to OpenAI in one request. The AI
checks each measured finding on the frames, adds what the skeleton cannot see (ski edging
and carving, pole touch, gate clearing, line), decides whether you were filmed from the
front or behind so sides become your own left and right, and writes the coaching. Any
number it quotes must match a measurement. <b>More &gt; AI settings</b> takes your own
OpenAI API key and lets you pick the model: gpt-6-luna (default, fast and cheapest),
gpt-6.1-sol (balanced) or gpt-6-astra (strongest), with their prices; you can also type
another model's name. Keys stay in memory unless you opt into
Windows Credential Manager; API usage is billed by OpenAI. Audio, athlete metadata,
filenames and Garmin readings are never sent, but images can identify the skier or place.</p>
<p>The <b>Turns</b> tab lists every measured turn; double-click to seek, <b>Replay selected
turn</b> loops it. <b>Details</b> shows every measurement (all turns, left- and
right-leaning on screen) with its definition, and the AI's verdict on each finding.
<b>More &gt; Biomechanics and research</b> explains each technical element and the studies
behind it. Measurements are 2D projections and the thresholds are coaching heuristics,
not validated norms; check findings against the video. Editing tracking, markers or the
setup makes an AI report outdated. <b>More &gt; Copy report</b> copies the report as text.</p>

<h2 id="files">Files and saving</h2>
<p>Everything saves automatically, next to the video:</p>
<ul>
<li><i>&lt;video&gt;.skianalys.json</i>: run details, markers, vertical references
and Garmin alignment.</li>
<li><i>&lt;video&gt;.skianalys.pose.npz</i>: the tracking.</li>
<li><i>&lt;video A&gt;.skianalys.overlay-&lt;video B&gt;.npz</i>: how run B lines up with
run A for the overlay, with any pinned gates. Delete it to line them up from scratch.</li>
<li><i>&lt;video&gt;.skianalys.feedback.json</i>: feedback setup, the per-turn
measurements and the coaching reports. This file is separate from the timing and
tracking data.</li>
</ul>
<p>The video itself is never changed. Keep these files together with the videos when you
move or back them up. The folder of the videos works as the project: Compare runs looks at
the other clips in the same folder.</p>

<h2 id="tips">Tips for good results</h2>
<ul>
<li><b>Camera position</b>: for inclination and angulation, film from behind or in front of the
skier. From the side they mostly show forward/backward lean.</li>
<li><b>Same spot</b>: the angles are 2D, measured in the image. Compare runs filmed from the
same place rather than reading them as exact 3D joint angles.</li>
<li><b>Close is better</b>: knee and hip angles of a skier far away are noisy; lean measurements
hold up better.</li>
<li><b>Tilted camera</b>: draw a vertical reference (8) along a gate pole.</li>
<li><b>Gate numbers</b>: use the course's real numbers so runs line up in comparisons.</li>
</ul>
"""


def _keys_table() -> str:
    rows = []
    for group, keys in KEYS:
        rows.append(f'<tr><td colspan="2"><br><b>{group}</b></td></tr>')
        for key, action in keys:
            rows.append(f"<tr><td><code>{key}</code>&nbsp;&nbsp;&nbsp;</td><td>{action}</td></tr>")
    return '<table cellspacing="0" cellpadding="2">' + "".join(rows) + "</table>"


def guide_html() -> str:
    contents = " · ".join(f'<a href="#{anchor}">{title}</a>' for anchor, title in SECTIONS)
    return f"<h1>Skianalys user guide</h1><p><b>Contents:</b> {contents}</p>" + BODY.replace(
        "{keys}", _keys_table()
    )


class HelpGuide(QDialog):
    """Non-modal, so it can stay open next to the main window."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Skianalys user guide")
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.resize(760, 820)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(True)
        self.browser.setHtml(guide_html())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)

    def show_section(self, anchor: str) -> None:
        self.browser.scrollToAnchor(anchor)
