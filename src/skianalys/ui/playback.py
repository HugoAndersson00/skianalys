"""Playback state for one clip: position, speed, direction and loop region."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from skianalys.core.video import FrameLoader
from skianalys.core.video.decoder import DEFAULT_CACHE_BYTES

SPEEDS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


class Playback(QObject):
    """Drives a FrameLoader from a timer. Frames arrive asynchronously via ``frame_shown``.

    ``index`` is the requested position; ``shown_index`` is the frame actually on screen.
    Playback follows the clip's real timestamps, so variable-frame-rate clips play at true
    speed and slow decoding skips frames instead of drifting.
    """

    frame_shown = Signal(int, object)  # index, BGRA image array
    position_changed = Signal(int)
    state_changed = Signal()
    _decoded = Signal(int, object)  # emitted on the loader thread

    def __init__(
        self,
        path: str | Path,
        parent: QObject | None = None,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
    ) -> None:
        super().__init__(parent)
        self._decoded.connect(self._on_decoded, Qt.ConnectionType.QueuedConnection)
        # BGRA is Qt's native 32-bit layout: the UI thread can draw it without converting.
        self.loader = FrameLoader(
            path, self._decoded.emit, pixel_format="bgra", cache_bytes=cache_bytes
        )
        self.info = self.loader.info
        self.last = self.info.frame_count - 1
        self._interval = 1 / self.info.average_fps if self.info.average_fps else 0.04

        self.index = 0
        self.shown_index = -1
        self._seq = 0  # request counter, to recognise stale background deliveries
        self._shown_seq = 0
        self._seq_of: dict[int, int] = {}  # index -> seq of its outstanding request
        self.speed = 1.0
        self.direction = 1
        self.loop_in: int | None = None
        self.loop_out: int | None = None
        self.loop_enabled = False

        self._anchor_wall = 0.0
        self._anchor_time = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(4)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self.seek(0)

    def close(self) -> None:
        self._timer.stop()
        self.loader.close()
        self._seq_of.clear()  # a frame still on its way is not to be shown any more

    # --- position ------------------------------------------------------------------------

    def seek(self, index: int) -> None:
        index = min(max(index, 0), self.last)
        if index == self.index and self.shown_index != -1:
            return
        self.index = index
        self._seq += 1
        image = self.loader.request(index)
        if image is not None:
            self._show(index, image, self._seq)
        else:
            self._seq_of[index] = self._seq
        self.position_changed.emit(index)

    def step(self, delta: int) -> None:
        self.pause()
        self.seek(self.index + delta)

    def _on_decoded(self, index: int, image) -> None:
        # Frames decoded in the background can arrive after a newer frame was shown
        # straight from the ready buffer; showing them would jump backwards.
        seq = self._seq_of.pop(index, None)
        if seq is not None and seq > self._shown_seq:
            self._show(index, image, seq)

    def _show(self, index: int, image, seq: int) -> None:
        self._shown_seq = seq
        self._seq_of = {i: s for i, s in self._seq_of.items() if s > seq}
        self.shown_index = index
        self.frame_shown.emit(index, image)

    # --- transport -----------------------------------------------------------------------

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def play(self, direction: int = 1) -> None:
        lo, hi = self._range()
        self.direction = 1 if direction >= 0 else -1
        if self.direction > 0 and not lo <= self.index < hi:
            self.seek(lo)
        elif self.direction < 0 and not lo < self.index <= hi:
            self.seek(hi)
        self._anchor(self.index)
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
        """L key: play forward, or go one speed faster if already playing forward."""
        if self.playing and self.direction > 0:
            self.faster()
        else:
            self.play(1)

    def reverse(self) -> None:
        """J key: play backwards, or go one speed faster if already playing backwards."""
        if self.playing and self.direction < 0:
            self.faster()
        else:
            self.play(-1)

    def set_speed(self, speed: float) -> None:
        if self.playing:
            self._anchor(self.index)
        self.speed = speed
        self.state_changed.emit()

    def faster(self) -> None:
        self.set_speed(next((s for s in SPEEDS if s > self.speed), SPEEDS[-1]))

    def slower(self) -> None:
        self.set_speed(next((s for s in reversed(SPEEDS) if s < self.speed), SPEEDS[0]))

    # --- loop ----------------------------------------------------------------------------

    def set_loop_in(self) -> None:
        self.loop_in = self.index
        if self.loop_out is not None and self.loop_out <= self.loop_in:
            self.loop_out = None
        self._update_loop()

    def set_loop_out(self) -> None:
        self.loop_out = self.index
        if self.loop_in is not None and self.loop_in >= self.loop_out:
            self.loop_in = None
        self._update_loop()

    def toggle_loop(self) -> None:
        if self.loop_in is not None and self.loop_out is not None:
            self.loop_enabled = not self.loop_enabled
            self.state_changed.emit()

    def clear_loop(self) -> None:
        self.loop_in = self.loop_out = None
        self._update_loop()

    def _update_loop(self) -> None:
        self.loop_enabled = self.loop_in is not None and self.loop_out is not None
        self.state_changed.emit()

    def _range(self) -> tuple[int, int]:
        if self.loop_enabled:
            assert self.loop_in is not None and self.loop_out is not None
            return self.loop_in, self.loop_out
        return 0, self.last

    # --- timing --------------------------------------------------------------------------

    def _anchor(self, index: int) -> None:
        self._anchor_wall = time.perf_counter()
        self._anchor_time = self.info.time_of(index)

    def _tick(self) -> None:
        elapsed = (time.perf_counter() - self._anchor_wall) * self.speed
        t = self._anchor_time + elapsed * self.direction
        lo, hi = self._range()
        if self.direction > 0 and t >= self.info.time_of(hi) + self._interval:
            self._wrap_or_stop(restart_at=lo, stop_at=hi)
        elif self.direction < 0 and t < self.info.time_of(lo):
            self._wrap_or_stop(restart_at=hi, stop_at=lo)
        else:
            self.seek(min(max(self.info.index_at(t), lo), hi))

    def _wrap_or_stop(self, restart_at: int, stop_at: int) -> None:
        if self.loop_enabled:
            self.seek(restart_at)
            self._anchor(restart_at)
        else:
            self.seek(stop_at)
            self.pause()
