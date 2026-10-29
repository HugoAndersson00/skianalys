"""Two clips on one clock, lined up at a shared moment (e.g. both skiers at gate 5)."""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from skianalys.core.video import ClipInfo
from skianalys.ui.playback import SPEEDS, Playback


def master_info(start: float, end: float, fps: float) -> ClipInfo:
    """A virtual clip spanning ``start``..``end`` seconds of synced time, so the regular
    Timeline can show and scrub it. Frame i is at synced time ``start + i / fps``."""
    rate = max(round(fps), 1)
    count = max(int((end - start) * rate) + 1, 2)
    return ClipInfo(
        path=Path("synced"),
        width=0,
        height=0,
        rotation=0,
        time_base=Fraction(1, rate),
        pts=tuple(range(count)),
    )


class SyncedPair(QObject):
    """Drives two Playbacks from one clock. Synced time ``t`` is 0 at the sync point;
    clip i shows its frame at time ``anchor_i + t`` (plus ``nudge`` frames for B).

    ``index`` is the position on the virtual ``info`` timeline (see master_info).
    """

    position_changed = Signal(int)  # index on the virtual timeline
    state_changed = Signal()
    range_changed = Signal()

    def __init__(self, a: Playback, b: Playback, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.clips = (a, b)
        for clip in self.clips:
            clip.pause()
        self.anchors = [0.0, 0.0]
        self.nudge = 0  # frames of B, added to B's anchor
        self.speed = 1.0
        self.direction = 1
        self.t = 0.0
        self._emitted = -1  # last index sent with position_changed
        self.step_seconds = 1 / (a.info.average_fps or 25)
        self._anchor_wall = 0.0
        self._anchor_t = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(4)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._update_range()

    # --- sync ----------------------------------------------------------------------------

    def offset(self, i: int) -> float:
        """Clip i's time at synced time 0."""
        if i == 1:
            b = self.clips[1].info
            return self.anchors[1] + self.nudge / (b.average_fps or 25)
        return self.anchors[0]

    def set_anchors(self, time_a: float, time_b: float) -> None:
        """Sync so that clip A at ``time_a`` and clip B at ``time_b`` show together."""
        self.anchors = [time_a, time_b]
        self.nudge = 0
        self._update_range()
        self.seek_time(0.0)

    def hold(self, i: int) -> None:
        """Keep clip i on the frame it shows now (it was moved on its own) and bring the
        other clip to the same synced time."""
        clip = self.clips[i]
        self.seek_time(clip.info.time_of(clip.index) - self.offset(i))

    def nudge_b(self, frames: int) -> None:
        """Shift B against A by whole frames (fine-tuning the sync)."""
        self.nudge += frames
        self._update_range()
        self.seek_time(self.t)

    def _update_range(self) -> None:
        starts = [-self.offset(i) for i in range(2)]
        ends = [clip.info.duration - self.offset(i) for i, clip in enumerate(self.clips)]
        self.t_min, self.t_max = min(starts), max(ends)
        self.info = master_info(self.t_min, self.t_max, 1 / self.step_seconds)
        self._emitted = -1  # indices mean something new now
        self.range_changed.emit()

    # --- position ------------------------------------------------------------------------

    @property
    def index(self) -> int:
        return self.index_of(self.t)

    def index_of(self, t: float) -> int:
        return min(max(round((t - self.t_min) / self.step_seconds), 0), self.info.frame_count - 1)

    def time_of_index(self, index: int) -> float:
        return self.t_min + self.info.time_of(index)

    def clip_time(self, i: int, t: float | None = None) -> float:
        return self.offset(i) + (self.t if t is None else t)

    def frame_in(self, i: int) -> int:
        """Clip i's frame nearest to the synced time (not the one before: rounding in
        the times must not put one clip a frame behind)."""
        info = self.clips[i].info
        half_frame = 0.5 / (info.average_fps or 25)
        return info.index_at(self.clip_time(i) + half_frame)

    def in_clip(self, i: int) -> bool:
        """Whether synced time ``t`` falls inside clip i (else it shows its first/last frame)."""
        return 0 <= self.clip_time(i) <= self.clips[i].info.duration + 1e-9

    def seek_time(self, t: float) -> None:
        self.t = min(max(t, self.t_min), self.t_max)
        for i, clip in enumerate(self.clips):
            clip.seek(self.frame_in(i))
        if self.index != self._emitted:
            self._emitted = self.index
            self.position_changed.emit(self.index)

    def seek(self, index: int) -> None:
        self.seek_time(self.time_of_index(index))

    def step(self, frames: int) -> None:
        self.pause()
        self.seek_time(self.t + frames * self.step_seconds)

    # --- transport -----------------------------------------------------------------------

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def play(self, direction: int = 1) -> None:
        self.direction = 1 if direction >= 0 else -1
        if self.direction > 0 and self.t >= self.t_max:
            self.seek_time(self.t_min)
        elif self.direction < 0 and self.t <= self.t_min:
            self.seek_time(self.t_max)
        self._anchor_wall, self._anchor_t = time.perf_counter(), self.t
        self._timer.start()
        self.state_changed.emit()

    def pause(self) -> None:
        if self.playing:
            self._timer.stop()
            self.state_changed.emit()

    def toggle(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play(1)

    def forward(self) -> None:
        if self.playing and self.direction > 0:
            self.faster()
        else:
            self.play(1)

    def reverse(self) -> None:
        if self.playing and self.direction < 0:
            self.faster()
        else:
            self.play(-1)

    def set_speed(self, speed: float) -> None:
        if self.playing:
            self._anchor_wall, self._anchor_t = time.perf_counter(), self.t
        self.speed = speed
        self.state_changed.emit()

    def faster(self) -> None:
        self.set_speed(next((s for s in SPEEDS if s > self.speed), SPEEDS[-1]))

    def slower(self) -> None:
        self.set_speed(next((s for s in reversed(SPEEDS) if s < self.speed), SPEEDS[0]))

    def _tick(self) -> None:
        elapsed = (time.perf_counter() - self._anchor_wall) * self.speed * self.direction
        t = self._anchor_t + elapsed
        # Every tick, not only when A's frame changes: B may have a higher frame rate.
        self.seek_time(t)
        if t >= self.t_max or t <= self.t_min:
            self.pause()

    def close(self) -> None:
        """Stop driving the clips (they belong to the caller, who closes them)."""
        self._timer.stop()
