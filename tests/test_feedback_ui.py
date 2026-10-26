"""Feedback integration and cancellable workers, with local fixture video and mock AI."""

import asyncio
import shutil

import pytest
from PySide6.QtCore import QSettings, QUrl
from test_feedback import make_track

from skianalys.core.feedback.analysis import make_report
from skianalys.core.feedback.models import (
    DEFAULT_MODEL,
    CoachPriority,
    CoachSummary,
    EvidenceReference,
    FeedbackContext,
    SavedFeedback,
    VisualBatch,
    VisualFinding,
)
from skianalys.core.feedback.storage import feedback_path, load_feedback, save_feedback
from skianalys.core.markers import Marker
from skianalys.core.pose.track import save_track
from skianalys.ui.feedback_job import FeedbackJob
from skianalys.ui.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path, cfr_video):
    clip = shutil.copy(cfr_video, tmp_path / "Training GS private athlete.mp4")
    save_track(clip, make_track(90))
    w = MainWindow(QSettings(str(tmp_path / "feedback.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    w.show()
    w.open_video(clip)
    qtbot.waitUntil(lambda: w.playback.shown_index == 0, timeout=3000)
    yield w
    w.feedback_panel.shutdown()
    w.close()


def marked_preview(window):
    p = window.feedback_panel
    p.discipline.setCurrentIndex(p.discipline.findData("GS"))
    p.view.setCurrentIndex(p.view.findData("front_rear"))
    for frame in (0, 22, 44, 66, 89):
        window.document.add_marker("edge", frame)
    p.refresh()
    return p


class Provider:
    """One result per supplied batch, using only frames the adapter was given."""

    calls = summaries = 0

    async def analyse(self, report, segments, frames):
        self.calls += 1
        assert all(
            f.frame in next(s.sample_frames for s in segments if s.id == f.segment_id)
            for f in frames
        )
        return (
            VisualBatch(
                findings=[
                    VisualFinding(
                        knowledge_id="transition",
                        kind="improvement",
                        confidence="high",
                        title="Abrupt rise between turns",
                        observation=(
                            "The torso rises abruptly while the legs extend "
                            "between the marked turns."
                        ),
                        why_it_matters="Rising abruptly delays the next edge change.",
                        cue="Flow low into the next turn.",
                        drill="Linked medium turns keeping the head at one height.",
                        view="front_rear",
                        skis_visible=True,
                        limitations=[],
                        references=[
                            EvidenceReference(segment_id=s.id, frames=s.sample_frames[2:4])
                            for s in segments
                        ],
                    )
                ]
            ),
            DEFAULT_MODEL,
            (120, 80),
        )

    async def summarise(self, report):
        self.summaries += 1
        fault = report.findings[0]
        summary = CoachSummary(
            overall="You rise abruptly between turns, which breaks the rhythm of the run.",
            priorities=[
                CoachPriority(
                    finding_id=fault.id, reason="It affects every turn.", focus_cue="Flow low"
                )
            ],
            strength_ids=[],
            next_run_plan=["Flow low through the first gates."],
        )
        return summary, DEFAULT_MODEL, (40, 30)


def test_menu_toolbar_and_local_evidence_without_upload(window):
    window.feedback_action.trigger()
    p = marked_preview(window)
    assert window.feedback_dock.isVisible()
    assert p.tabs.count() == 3
    assert p.turns.rowCount() == 4
    assert p.analyse_button.isEnabled()
    assert "original images" in p.estimate.toolTip()
    assert "Zwoelfer" in p.research.toPlainText()
    assert p.job is None
    saved = load_feedback(window.document.video_path)
    assert saved.report.status == "local"


def test_seek_and_loop_links_control_main_player(qtbot, window):
    p = marked_preview(window)
    p._link(QUrl("seek:22"))
    qtbot.waitUntil(lambda: window.playback.shown_index == 22, timeout=3000)
    p._link(QUrl("loop:22:44"))
    assert window.playback.loop_in == 22 and window.playback.loop_out == 44
    assert window.playback.loop_enabled and window.playback.playing
    window.playback.pause()


def test_ai_result_saved_and_not_overwritten_by_local_evidence(qtbot, window, monkeypatch):
    p = marked_preview(window)
    mock = Provider()
    monkeypatch.setattr("skianalys.ui.feedback_job.OpenAIProvider", lambda *args: mock)
    p._api_key = "test-session-key"
    p.start_analysis()
    qtbot.waitUntil(lambda: p.job is None, timeout=10000)
    assert p.report.status == "complete" and p.report.priority_ids
    assert mock.calls == 1 and mock.summaries == 1
    assert "Coach's summary" in p.overview.toPlainText()
    assert "Plan for your next run" in p.overview.toPlainText()
    saved = load_feedback(window.document.video_path)
    assert saved.report.status == "complete"
    assert "test-session-key" not in feedback_path(window.document.video_path).read_text()
    assert "test-session-key" not in str(p.settings.allKeys())
    p.show_local()
    assert p._displayed().status == "local"
    assert load_feedback(window.document.video_path).report.status == "complete"


def test_marker_changes_mark_report_outdated_and_invalidate_callbacks(window):
    p = marked_preview(window)
    p.report = p.preview.model_copy(deep=True)
    p.report.status = "complete"
    token = p._generation
    stale = p.preview.model_copy(deep=True)
    window.document.add_marker("gate", 30)
    p._succeeded(token, stale)
    assert p.report is not stale
    assert "Outdated report" in p.overview.toPlainText()
    p.refresh()
    assert "Outdated report" in p.overview.toPlainText()


def test_saved_range_restores_without_changing_playback_loop(window):
    p = marked_preview(window)
    p.set_loop_range((12, 70))
    p.range_box.setCurrentIndex(1)
    p.refresh()
    assert load_feedback(window.document.video_path).context.start_frame == 12
    video = window.document.video_path
    window.close_video()
    window.open_video(video)
    p.refresh()
    assert p.context().start_frame == 12 and p.context().end_frame == 70
    assert p.range_box.currentData() == "saved"
    assert window.playback.loop_in is None


def test_corrupt_saved_report_is_preserved(window):
    video = window.document.video_path
    window.close_video()
    file = feedback_path(video)
    original = '{"version":99}'
    file.write_text(original, encoding="utf-8")
    window.open_video(video)
    p = marked_preview(window)
    assert p.preview is not None and p._save_blocked
    assert file.read_text(encoding="utf-8") == original


def test_ai_settings_session_and_vault_preferences(window, monkeypatch):
    p = window.feedback_panel
    values = []
    monkeypatch.setattr("skianalys.core.feedback.credentials.load_key", lambda: "remembered-key")
    monkeypatch.setattr("skianalys.core.feedback.credentials.save_key", values.append)

    def accept(dialog):
        dialog.key.setText("new-session-key")
        dialog.remember.setChecked(False)
        return dialog.DialogCode.Accepted

    monkeypatch.setattr("skianalys.ui.feedback_panel.AISettings.exec", accept)
    p.configure_ai()
    assert p._api_key == "new-session-key"
    assert values == [""]
    p.settings.sync()
    assert "new-session-key" not in str(p.settings.allKeys())


def test_closing_video_cancels_job_and_does_not_attach_old_results(qtbot, window, monkeypatch):
    p = marked_preview(window)

    class Waiting:
        async def analyse(self, *args):
            await asyncio.sleep(30)

    monkeypatch.setattr("skianalys.ui.feedback_job.OpenAIProvider", lambda *args: Waiting())
    p._api_key = "test-key"
    p.start_analysis()
    qtbot.waitUntil(lambda: "Analysing" in p.status.text(), timeout=5000)
    window.close_video()
    qtbot.waitUntil(lambda: p.job is None, timeout=5000)
    assert p.document is None and p.report is None


def worker_report(window, times=None):
    track = make_track(90)
    context = FeedbackContext(discipline="GS", start_frame=0, end_frame=89, view="front_rear")
    # Ten short marked turns require three batches, exercising checkpoints.
    data = window.document.data
    data.markers = [Marker("edge", n, n / 30) for n in range(0, 90, 8)]
    report = make_report(
        window.document.video_path, track, data, track.times, context, DEFAULT_MODEL
    )
    return track, report


def test_completed_batches_survive_a_later_failure(qtbot, window):
    track, report = worker_report(window)

    class Failing(Provider):
        async def analyse(self, *args):
            if self.calls:
                raise OSError("test failure, no real network")
            return await super().analyse(*args)

    job = FeedbackJob(
        window.document.video_path, track, report, "test-key", DEFAULT_MODEL, provider=Failing()
    )
    updates, failures = [], []
    job.updated.connect(updates.append)
    job.failed.connect(failures.append)
    with qtbot.waitSignal(job.finished, timeout=10000):
        job.start()
    assert len(updates) == 1 and updates[0].completed_batches == 1
    assert updates[0].status == "partial" and failures
    assert job.report.completed_batches == 1


def test_worker_can_cancel_an_inflight_request(qtbot, window):
    track, report = worker_report(window)

    class Waiting:
        async def analyse(self, *args):
            await asyncio.sleep(30)

    job = FeedbackJob(
        window.document.video_path, track, report, "test-key", DEFAULT_MODEL, provider=Waiting()
    )
    failures, progress = [], []
    job.failed.connect(failures.append)
    job.progress.connect(lambda text, *_: progress.append(text))
    job.start()
    qtbot.waitUntil(lambda: "Analysing visible movement" in progress, timeout=5000)
    with qtbot.waitSignal(job.finished, timeout=5000):
        job.cancel()
    assert failures == [""]


def test_retry_resumes_completed_batches_without_repeating_requests(qtbot, window):
    track, report = worker_report(window)
    report.completed_batches = 1
    report.total_batches = 3
    report.status = "partial"
    provider = Provider()
    job = FeedbackJob(
        window.document.video_path, track, report, "test-key", DEFAULT_MODEL, provider=provider
    )
    with qtbot.waitSignal(job.finished, timeout=10000):
        job.start()
    assert provider.calls == job.report.total_batches - 1
    assert provider.summaries == 1
    assert job.report.status == "complete" and job.report.summary
    # The same pattern seen in two batches is one finding citing both.
    assert len(job.report.findings) == 1
    assert len(job.report.findings[0].references) > 4


def test_failed_summary_keeps_findings_and_retry_only_summarises(qtbot, window):
    track, report = worker_report(window)

    class NoSummary(Provider):
        async def summarise(self, report):
            raise OSError("test failure, no real network")

    job = FeedbackJob(
        window.document.video_path, track, report, "test-key", DEFAULT_MODEL, provider=NoSummary()
    )
    updates, failures = [], []
    job.updated.connect(updates.append)
    job.failed.connect(failures.append)
    with qtbot.waitSignal(job.finished, timeout=10000):
        job.start()
    partial = updates[-1]
    assert failures and partial.status == "partial" and partial.summary is None
    assert partial.completed_batches == partial.total_batches and partial.findings
    provider = Provider()
    job = FeedbackJob(
        window.document.video_path, track, partial, "test-key", DEFAULT_MODEL, provider=provider
    )
    with qtbot.waitSignal(job.finished, timeout=10000):
        job.start()
    assert provider.calls == 0 and provider.summaries == 1
    assert job.report.status == "complete" and job.report.summary


def test_newer_report_does_not_damage_existing_clip_sidecar(window):
    p = marked_preview(window)
    window.document.save()
    primary = window.document.video_path.with_name(
        window.document.video_path.name + ".skianalys.json"
    )
    before = primary.read_bytes()
    save_feedback(window.document.video_path, SavedFeedback(context=p.context(), report=p.preview))
    assert primary.read_bytes() == before


def test_compact_panel_and_options_keep_report_accessible(window):
    p = marked_preview(window)
    window.show_feedback()
    assert not p.range_box.isVisible() and not p.course.isVisible()
    assert not p.cancel_button.isVisible() and not p.track_button.isVisible()
    assert "Quick review" in p.overview.toPlainText()
    p._link(QUrl("action:options"))
    assert p.options_dialog.isVisible() and p.range_box.isVisible()
    p.options_dialog.hide()


def test_empty_ai_response_shows_explanation_and_offline_report(qtbot, window, monkeypatch):
    p = marked_preview(window)

    class EmptyProvider:
        async def analyse(self, *args):
            return VisualBatch(findings=[]), DEFAULT_MODEL, (100, 20)

    monkeypatch.setattr("skianalys.ui.feedback_job.OpenAIProvider", lambda *args: EmptyProvider())
    p._api_key = "test-key"
    p.start_analysis()
    qtbot.waitUntil(lambda: p.job is None, timeout=10000)
    assert p.report.status == "complete"
    assert "No reliable coaching observations" in p.overview.toPlainText()
    assert "Quick review" in p.overview.toPlainText()


def test_failure_remains_in_report_after_refresh(window):
    p = marked_preview(window)
    p._failed(p._generation, "The AI response was incomplete. Try a shorter range.")
    p.refresh()
    assert "AI report not produced" in p.overview.toPlainText()
    assert "shorter range" in p.overview.toPlainText()
    assert "shorter range" in load_feedback(window.document.video_path).analysis_error
