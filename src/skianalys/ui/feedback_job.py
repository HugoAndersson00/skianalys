"""Cancellable cloud analysis with one decoder and async client per worker."""

from __future__ import annotations

import asyncio
import threading
from contextlib import suppress

from PySide6.QtCore import QThread, Signal

from skianalys.core.feedback.analysis import BATCH_SIZE, cloud_segments
from skianalys.core.feedback.provider import (
    FrameInput,
    OpenAIProvider,
    crop_skier,
    friendly_error,
    jpeg_data_url,
)
from skianalys.core.feedback.validation import (
    merge_findings,
    select_priorities,
    validate_findings,
    validate_summary,
)
from skianalys.core.video import VideoDecoder


class FeedbackJob(QThread):
    progress = Signal(str, int, int)
    updated = Signal(object)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, video, track, report, api_key, model, parent=None, provider=None):
        super().__init__(parent)
        self.video = video
        self.track = track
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
        segments = cloud_segments(self.report)
        batches = [segments[i : i + BATCH_SIZE] for i in range(0, len(segments), BATCH_SIZE)]
        if not batches:
            raise ValueError("No assessable sequences.")
        self.report.total_batches = len(batches)
        with VideoDecoder(self.video, cache_bytes=32 * 2**20) as decoder:
            for number, batch in enumerate(batches, 1):
                if number <= self.report.completed_batches:
                    continue
                self.check_cancelled()
                self.progress.emit("Preparing original video frames", number - 1, len(batches))
                frames = []
                for segment in batch:
                    for frame in segment.sample_frames:
                        self.check_cancelled()
                        rgb = decoder.frame(frame)
                        frames.append(
                            FrameInput(
                                segment.id,
                                frame,
                                decoder.info.time_of(frame),
                                jpeg_data_url(crop_skier(rgb, self.track.boxes[frame]), 768),
                            )
                        )
                    frame = segment.sample_frames[len(segment.sample_frames) // 2]
                    frames.append(
                        FrameInput(
                            segment.id,
                            frame,
                            decoder.info.time_of(frame),
                            jpeg_data_url(decoder.frame(frame), 1280),
                            context=True,
                        )
                    )
                self.progress.emit("Analysing visible movement", number - 1, len(batches))
                visual, model, usage = await self.provider.analyse(self.report, batch, frames)
                self.check_cancelled()
                findings, rejected = validate_findings(
                    visual, self.report, {s.id for s in batch}, self.report.rejection_reasons,
                )
                self.report.findings = merge_findings(self.report.findings, findings)
                self.report.model = model
                self.report.input_tokens += usage[0]
                self.report.output_tokens += usage[1]
                self.report.rejected_findings += rejected
                self.report.completed_batches = number
                # Stays partial until the coach summary exists, so a retry resumes there.
                last = number == len(batches)
                self.report.status = "complete" if last and not self.report.findings else "partial"
                select_priorities(self.report)
                self.updated.emit(self.report.model_copy(deep=True))
                self.progress.emit("Analysis complete", number, len(batches))
        if self.report.findings and self.report.summary is None:
            self.check_cancelled()
            self.progress.emit("Writing the coach's summary", len(batches), len(batches))
            summary, model, usage = await self.provider.summarise(self.report)
            self.check_cancelled()
            self.report.summary = validate_summary(summary, self.report)
            self.report.model = model
            self.report.input_tokens += usage[0]
            self.report.output_tokens += usage[1]
        self.report.status = "complete"
        select_priorities(self.report)
        self.succeeded.emit(self.report.model_copy(deep=True))
