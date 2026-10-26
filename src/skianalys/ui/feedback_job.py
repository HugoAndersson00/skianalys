"""Cancellable AI coaching: key frames from the video, one request, checked output."""

from __future__ import annotations

import asyncio
import threading
from contextlib import suppress

from PySide6.QtCore import QThread, Signal

from skianalys.core.feedback.coach import (
    COACH_PROMPT,
    MAX_COACH_TOKENS,
    AiCoaching,
    encode_frames,
    key_frames,
    request_content,
    validate,
)
from skianalys.core.feedback.provider import OpenAIProvider, friendly_error
from skianalys.core.video import VideoDecoder


class FeedbackJob(QThread):
    progress = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, video, track, biomech, report, api_key, model, parent=None, provider=None):
        super().__init__(parent)
        self.video = video
        self.track = track
        self.biomech = biomech  # the BiomechRun behind ``report``: turns and their phases
        self.report = report.model_copy(deep=True)
        self.provider = provider or OpenAIProvider(api_key, model)
        self._cancel = threading.Event()
        self._loop = self._task = None

    def cancel(self):
        self._cancel.set()
        loop, task = self._loop, self._task
        if loop is not None and task is not None:
            with suppress(RuntimeError):  # already closed after completion
                loop.call_soon_threadsafe(task.cancel)

    def check_cancelled(self):
        if self._cancel.is_set():
            raise asyncio.CancelledError

    def run(self):
        loop = asyncio.new_event_loop()
        self._loop = loop
        try:
            self._task = loop.create_task(self._work())
            loop.run_until_complete(self._task)
        except asyncio.CancelledError:
            self.failed.emit("")
        except Exception as exc:
            self.failed.emit(friendly_error(exc))
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            self._task = self._loop = None
            loop.close()
            self.provider = None  # release session credentials

    async def _work(self):
        self.check_cancelled()
        context, measured = self.report.context, self.report.measured
        frames = key_frames(self.biomech, measured)
        if not frames:
            raise ValueError("No measured turns to analyse.")
        self.progress.emit("Preparing key frames from the original video")
        with VideoDecoder(self.video, cache_bytes=32 * 2**20) as decoder:
            images = encode_frames(decoder, self.track, frames, self.check_cancelled)
        content = request_content(
            self.biomech, measured, context.discipline, context.course_context, images
        )
        self.progress.emit("The AI coach is reviewing the key frames")
        ai, model, usage = await self.provider.complete(
            COACH_PROMPT, content, AiCoaching, MAX_COACH_TOKENS
        )
        self.check_cancelled()
        report = self.report
        report.coaching = validate(ai, measured, self.biomech, context.discipline)
        report.model = model
        report.input_tokens, report.output_tokens = usage
        self.succeeded.emit(report.model_copy(deep=True))
