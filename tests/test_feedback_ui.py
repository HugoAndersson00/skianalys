"""Feedback panel and the AI coaching worker, with a local fixture video and a mock AI."""

import asyncio
import shutil

import pytest
from PySide6.QtCore import QSettings, QUrl
from test_feedback import make_track

from skianalys.core.feedback.analysis import make_report
from skianalys.core.feedback.coach import AiCoaching, AiItem
from skianalys.core.feedback.models import (
    DEFAULT_MODEL,
    MODELS,
    FeedbackContext,
    SavedFeedback,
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
    for frame in (0, 22, 44, 66, 89):  # where the synthetic skier's lean reverses
        window.document.add_marker("edge", frame)
    p.refresh()
    return p


class Provider:
    """Answers with coaching that cites the measured candidates and real turns."""

    calls = 0

    async def complete(self, instructions, content, schema, max_tokens):
        self.calls += 1
        assert schema is AiCoaching and any(c["type"] == "input_image" for c in content)
        item = AiItem(
            element="edge_build",
            candidate_id="F1",
            title="Build the edge earlier above the gate",
            observation="Your edge angle builds late in turns 1 and 2.",
            biomechanics="A late edge build moves the force peak under the gate.",
            cue="Tip the new outside ski right after the release.",
            drill="Railroad tracks.",
            progression="Brushes, then course.",
            turns=[1, 2],
            confidence="high",
        )
        coaching = AiCoaching(
            facing="away_from_camera",
            summary="You ski a clean, compact rhythm; the edge build is the main limiter.",
            work_on=[item, item.model_copy(update={"element": "hands", "candidate_id": ""})],
            strengths=[item.model_copy(update={"element": "transition", "candidate_id": ""})],
            next_run_focus="Edge on before the gate.",
            reviews=[],
        )
        return coaching, DEFAULT_MODEL, (120, 80)


class Waiting:
    async def complete(self, *args):
        await asyncio.sleep(30)


def test_measured_review_works_offline(window):
    window.feedback_action.trigger()
    p = marked_preview(window)
    assert window.feedback_dock.isVisible()
    assert p.tabs.count() == 3 and p.turns.rowCount() == 4
    assert "Measured review" in p.overview.toPlainText()
    assert "Work on" in p.overview.toPlainText() and "Strengths" in p.overview.toPlainText()
    assert p.analyse_button.isEnabled()
    assert "original images" in p.estimate.toolTip() and "gpt-6-luna" in p.estimate.text()
    assert "Zwoelfer" in p.research.toPlainText()
    assert p.job is None
    saved = load_feedback(window.document.video_path)
    assert saved.report.status == "local" and len(saved.report.turns) == 4


def test_turn_links_and_rows_control_the_player(qtbot, window):
    p = marked_preview(window)
    p._link(QUrl("seek:22"))
    qtbot.waitUntil(lambda: window.playback.shown_index == 22, timeout=3000)
    p._link(QUrl("loop:22:44"))
    assert window.playback.loop_in == 22 and window.playback.loop_out == 44
    assert window.playback.loop_enabled and window.playback.playing
    window.playback.pause()
    p.turns.selectRow(1)
    p._replay_row()
    assert window.playback.loop_in == p.preview.turns[1].start_frame
    window.playback.pause()


def test_ai_coaching_is_saved_and_kept_beside_the_measured_review(qtbot, window, monkeypatch):
    p = marked_preview(window)
    mock = Provider()
    monkeypatch.setattr("skianalys.ui.feedback_job.OpenAIProvider", lambda *args: mock)
    p._api_key = "test-session-key"
    p.start_analysis()
    qtbot.waitUntil(lambda: p.job is None, timeout=10000)
    assert mock.calls == 1 and p.report.status == "complete"
    text = p.overview.toPlainText()
    assert "AI coaching" in text and "Build the edge earlier" in text
    assert "Filmed from behind" in text
    saved = load_feedback(window.document.video_path)
    assert saved.report.coaching.work_on[0].title.startswith("Build the edge")
    assert "test-session-key" not in feedback_path(window.document.video_path).read_text()
    assert "test-session-key" not in str(p.settings.allKeys())
    p.show_local()
    assert "Measured review" in p.overview.toPlainText()
    assert load_feedback(window.document.video_path).report.status == "complete"
    p.show_ai_report()
    assert "AI coaching" in p.overview.toPlainText()


def test_marker_changes_mark_report_outdated_and_invalidate_callbacks(window):
    p = marked_preview(window)
    ai = p.preview.model_copy(deep=True)
    ai.coaching = ai.measured.model_copy(update={"source": "ai"})
    p.report = ai
    token = p._generation
    window.document.add_marker("gate", 30)
    p._succeeded(token, ai.model_copy(deep=True))  # from before the change: ignored
    assert p.report is ai
    p.refresh()
    assert "Outdated report" in p.overview.toPlainText()
    assert "AI coaching" in p.overview.toPlainText()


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


def test_old_report_keeps_its_setup_and_is_measured_again(window):
    video = window.document.video_path
    window.close_video()
    feedback_path(video).write_text(
        '{"version": 1, "context": {"discipline": "SL", "start_frame": 0, "end_frame": 80,'
        ' "view": "side", "course_context": "Flush", "comparable_turns": false}}',
        encoding="utf-8",
    )
    window.open_video(video)
    p = window.feedback_panel
    assert p.discipline.currentData() == "SL" and p.view.currentData() == "side"
    assert p.course.text() == "Flush" and not p._save_blocked


def test_ai_settings_session_and_vault_preferences(window, monkeypatch):
    p = window.feedback_panel
    values = []
    monkeypatch.setattr("skianalys.core.feedback.credentials.load_key", lambda: "remembered-key")
    monkeypatch.setattr("skianalys.core.feedback.credentials.save_key", values.append)

    def accept(dialog):
        assert [dialog.model.itemText(i) for i in range(dialog.model.count())] == list(MODELS)
        assert dialog.model.currentText() == "gpt-6-luna" and "cheapest" in dialog.price.text()
        dialog.key.setText("new-session-key")
        dialog.model.setCurrentIndex(dialog.model.findText("gpt-6.1-sol"))
        assert "USD 2 per million input" in dialog.price.text()
        dialog.remember.setChecked(False)
        return dialog.DialogCode.Accepted

    monkeypatch.setattr("skianalys.ui.feedback_panel.AISettings.exec", accept)
    p.configure_ai()
    assert p._api_key == "new-session-key" and p.model == "gpt-6.1-sol"
    assert values == [""]
    p.settings.sync()
    assert "new-session-key" not in str(p.settings.allKeys())


def test_the_old_default_model_moves_to_luna(tmp_path, qtbot):
    from skianalys.ui.feedback_panel import FeedbackPanel

    settings = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    settings.setValue("feedback/model", "gpt-6-astra")
    panel = FeedbackPanel(settings)
    qtbot.addWidget(panel)
    assert panel.model == "gpt-6-luna"
    settings.setValue("feedback/model", "gpt-6-astra")  # chosen again later: kept
    assert FeedbackPanel(settings).model == "gpt-6-astra"


def test_closing_video_cancels_job_and_does_not_attach_old_results(qtbot, window, monkeypatch):
    p = marked_preview(window)
    monkeypatch.setattr("skianalys.ui.feedback_job.OpenAIProvider", lambda *args: Waiting())
    p._api_key = "test-key"
    p.start_analysis()
    qtbot.waitUntil(lambda: "reviewing" in p.status.text(), timeout=5000)
    window.close_video()
    qtbot.waitUntil(lambda: p.job is None, timeout=5000)
    assert p.document is None and p.report is None


def worker_inputs(window):
    track = make_track(90)
    context = FeedbackContext(discipline="GS", start_frame=0, end_frame=89)
    data = window.document.data
    data.markers = [Marker("edge", n, n / 30) for n in (0, 22, 44, 66, 89)]
    report, run = make_report(
        window.document.video_path, track, data, track.times, context, DEFAULT_MODEL
    )
    return track, report, run


def test_worker_can_cancel_an_inflight_request(qtbot, window):
    track, report, run = worker_inputs(window)
    job = FeedbackJob(
        window.document.video_path,
        track,
        run,
        report,
        "test-key",
        DEFAULT_MODEL,
        provider=Waiting(),
    )
    failures, progress = [], []
    job.failed.connect(failures.append)
    job.progress.connect(progress.append)
    job.start()
    qtbot.waitUntil(lambda: any("reviewing" in t for t in progress), timeout=5000)
    with qtbot.waitSignal(job.finished, timeout=5000):
        job.cancel()
    assert failures == [""]


def test_worker_failure_keeps_the_measured_report(qtbot, window):
    track, report, run = worker_inputs(window)

    class Failing:
        async def complete(self, *args):
            raise OSError("test failure, no real network")

    job = FeedbackJob(
        window.document.video_path,
        track,
        run,
        report,
        "test-key",
        DEFAULT_MODEL,
        provider=Failing(),
    )
    failures, done = [], []
    job.failed.connect(failures.append)
    job.succeeded.connect(done.append)
    with qtbot.waitSignal(job.finished, timeout=10000):
        job.start()
    assert failures and "internet connection" in failures[0] and not done
    assert job.report.coaching is None and job.report.measured.work_on


def test_failure_remains_in_report_after_refresh(window):
    p = marked_preview(window)
    p._failed(p._generation, "The AI response was incomplete. Try a shorter range.")
    p.refresh()
    assert "AI coaching not produced" in p.overview.toPlainText()
    assert "shorter range" in p.overview.toPlainText()
    assert "shorter range" in load_feedback(window.document.video_path).analysis_error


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
    assert "Measured review" in p.overview.toPlainText()
    p._link(QUrl("action:options"))
    assert p.options_dialog.isVisible() and p.range_box.isVisible()
    p.options_dialog.hide()
