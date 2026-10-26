"""Feedback reports, storage and the cloud boundary; no paid calls or credential access."""

import asyncio
import base64
import io
import json
from types import SimpleNamespace

import av
import httpx
import numpy as np
import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError
from test_analysis import skier

from skianalys.core.clipdata import ClipData
from skianalys.core.feedback.analysis import fingerprint, make_report, request_estimate
from skianalys.core.feedback.biomech.clip import measure_clip
from skianalys.core.feedback.coach import AiCoaching, AiItem, validate
from skianalys.core.feedback.models import (
    DEFAULT_MODEL,
    MODELS,
    FeedbackContext,
    FeedbackReport,
    SavedFeedback,
)
from skianalys.core.feedback.provider import (
    AnalysisResponseError,
    OpenAIProvider,
    crop_skier,
    friendly_error,
    jpeg_data_url,
)
from skianalys.core.feedback.storage import feedback_path, load_feedback, save_feedback
from skianalys.core.markers import Marker
from skianalys.core.pose.skeleton import L_KNEE
from skianalys.core.pose.track import DETECTED, PoseTrack
from skianalys.core.runinfo import RunInfo
from skianalys.ui.feedback_view import details_html, overview_html, research_html


def make_track(count=181):
    times = np.arange(count) / 30
    lean = 30 * np.sin(times * np.pi / 0.75)
    points = np.stack([skier(v, v / 2) for v in lean]).astype(np.float32)
    scores = np.where(np.isfinite(points[:, :, 0]), 0.9, 0).astype(np.float32)
    boxes = np.tile([350, 580, 650, 820], (count, 1)).astype(np.float32)
    return PoseTrack(points, scores, boxes, np.full(count, DETECTED, np.uint8), times=times)


@pytest.fixture
def inputs(tmp_path):
    path = tmp_path / "Private athlete GS run.mp4"
    path.write_bytes(b"video identity")
    track = make_track()
    data = ClipData(
        run=RunInfo(athlete="Private athlete", discipline="GS"),
        # Edge changes where the lean reverses: every half period of 22.5 frames.
        markers=[Marker("edge", frame, track.times[frame]) for frame in (0, 22, 45, 67, 90)],
    )
    context = FeedbackContext(discipline="GS", start_frame=0, end_frame=180)
    return path, track, data, context


@pytest.fixture
def report(inputs):
    path, track, data, context = inputs
    return make_report(path, track, data, track.times, context, DEFAULT_MODEL)[0]


def completed_response(text):
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": DEFAULT_MODEL,
            "output": [
                {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        },
    )


def test_marked_turns_are_measured_and_coached(report):
    assert report.boundaries == "markers" and len(report.turns) == 4
    assert report.turns[0].start_time == 0 and report.turns[0].end_time == pytest.approx(22 / 30)
    assert report.turns[0].values["peak_inclination"] > 15
    assert report.status == "local" and report.coaching is None
    assert len(report.measured.work_on) >= 2 and report.measured.strengths
    assert set(report.measured.work_on[0].turns) <= {t.number for t in report.turns}


def test_view_override_hides_what_the_view_cannot_show(inputs):
    path, track, data, context = inputs
    side = context.model_copy(update={"view": "side"})
    report, _ = make_report(path, track, data, track.times, side, DEFAULT_MODEL)
    assert all(t.view == "side" for t in report.turns)
    assert all(t.values["angulation_apex"] is None for t in report.turns)


def test_invalid_track_and_timestamps_fail(inputs):
    path, track, data, context = inputs
    with pytest.raises(ValueError):
        make_report(path, track, data, track.times[:-1], context, DEFAULT_MODEL)
    times = track.times.copy()
    times[20] = times[19]
    with pytest.raises(ValueError):
        make_report(path, track, data, times, context, DEFAULT_MODEL)


def test_fingerprint_tracks_inputs_but_ignores_identity(inputs):
    path, track, data, context = inputs
    initial = fingerprint(path, track, data, track.times, context, DEFAULT_MODEL)
    data.run.athlete = "Changed private identity"
    assert fingerprint(path, track, data, track.times, context, DEFAULT_MODEL) == initial
    data.markers[0].frame = 1
    assert fingerprint(path, track, data, track.times, context, DEFAULT_MODEL) != initial
    data.markers[0].frame = 0
    track.scores[1, L_KNEE] = 0.1
    assert fingerprint(path, track, data, track.times, context, DEFAULT_MODEL) != initial
    assert fingerprint(path, None, data, track.times, context, "other-model") != initial


def test_save_roundtrip_and_corrupt_or_newer_files_preserved(inputs, report):
    path, *_ = inputs
    saved = SavedFeedback(context=report.context, report=report)
    save_feedback(path, saved)
    assert load_feedback(path) == saved
    file = feedback_path(path)
    file.write_text('{"version":99}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_feedback(path)
    assert file.read_text(encoding="utf-8") == '{"version":99}'
    file.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_feedback(path)


def test_version_one_file_keeps_its_setup(inputs):
    path, *_ = inputs
    old = {
        "version": 1,
        "context": {
            "discipline": "SL",
            "start_frame": 10,
            "end_frame": 120,
            "view": "front_rear",
            "course_context": "Steep",
            "comparable_turns": True,
        },
        "report": {"findings": []},
    }
    feedback_path(path).write_text(json.dumps(old), encoding="utf-8")
    saved = load_feedback(path)
    assert saved.report is None
    assert saved.context == FeedbackContext(
        discipline="SL", start_frame=10, end_frame=120, view="frontal", course_context="Steep"
    )


def test_items_must_refer_to_measured_turns(report):
    payload = report.model_dump()
    payload["measured"]["work_on"][0]["turns"] = [99]
    with pytest.raises(ValidationError):
        FeedbackReport.model_validate(payload)


def test_provider_image_encoding_and_padding():
    image = np.zeros((96, 160, 3), np.uint8)
    cropped = crop_skier(image, np.array([60, 20, 85, 70]))
    assert cropped.shape[1] > 25 and cropped.shape[0] > 50
    encoded = jpeg_data_url(cropped, 50)
    with av.open(io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))) as container:
        decoded = next(container.decode(video=0))
        assert max(decoded.width, decoded.height) <= 50


def test_request_estimate_matches_the_single_request(report):
    images, requests, cost = request_estimate(report, DEFAULT_MODEL)
    assert images == 3 * len(report.turns) + 2 and requests == 1 and "USD" in cost
    assert "depends" in request_estimate(report, "custom-vision-model")[2]
    costs = [float(request_estimate(report, m)[2].split()[2]) for m in MODELS]
    assert costs == sorted(costs) and costs[0] < costs[-1]  # luna, sol, astra
    empty = report.model_copy(update={"turns": []})
    assert request_estimate(empty, DEFAULT_MODEL) == (0, 0, "")


def test_error_messages_do_not_echo_credentials():
    secret = "sk-secret-test-do-not-echo"
    assert secret not in friendly_error(ValueError(secret))
    assert "key" in friendly_error(SimpleNamespace(status_code=401))


def test_incomplete_sdk_output_is_actionable_without_retry(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "id": "resp_incomplete",
                "object": "response",
                "created_at": 1,
                "status": "incomplete",
                "model": DEFAULT_MODEL,
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "id": "msg_partial",
                        "type": "message",
                        "role": "assistant",
                        "status": "incomplete",
                        "content": [
                            {"type": "output_text", "text": '{"work_on": [', "annotations": []}
                        ],
                    }
                ],
            },
        )

    monkeypatch.setattr(
        "openai.AsyncOpenAI",
        lambda **kwargs: AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        ),
    )
    provider = OpenAIProvider("test-key", DEFAULT_MODEL)
    with pytest.raises(AnalysisResponseError) as exc:
        asyncio.run(provider.complete("Coach.", [], AiCoaching, 100))
    assert "measured report is kept" in friendly_error(exc.value) and len(calls) == 1


def ai_coaching(report):
    item = AiItem(
        element=report.measured.work_on[0].element,
        candidate_id="F1",
        title="Hands <script>alert('x')</script> forward",
        observation="Your inside hand drops at the apex in turns 2 and 3.",
        biomechanics="A low inside hand drags the shoulder down and banks the trunk.",
        cue="Inside glove forward.",
        drill="Pole held in front.",
        progression="Then course.",
        turns=[2, 3],
        confidence="high",
    )
    ai = AiCoaching(
        facing="toward_camera",
        summary="You ski with strong inclination; the inside hand limits the turn shape.",
        work_on=[item, item.model_copy(update={"element": "edge_build", "candidate_id": ""})],
        strengths=[item.model_copy(update={"element": "transition", "candidate_id": ""})],
        next_run_focus="Inside glove forward every turn.",
        reviews=[],
    )
    return ai


def test_rendering_escapes_ai_prose_and_labels_the_source(inputs, report):
    path, track, data, context = inputs
    ai = ai_coaching(report)
    run = measure_clip(track, data, track.times, 0, 180)
    assert [m.number for m in run.turns] == [t.number for t in report.turns]
    report.coaching = validate(ai, report.measured, run, "GS")
    html = overview_html(report)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "AI coaching · GS" in html and "Work on" in html and "Strengths" in html
    assert "Filmed from the front" in html and 'href="loop:' in html
    assert "Measured review · GS" in overview_html(report, show_measured=True)
    assert "Outdated report" in overview_html(report, outdated=True)
    assert "AI coaching not produced" in overview_html(report, error="Network down")


def test_measured_review_offers_ai_and_details_list_measurements(report):
    html = overview_html(report)
    assert "Measured review" in html and 'href="action:ai"' in html
    details = details_html(report)
    assert "Peak inclination" in details and "Left-leaning" in details
    assert "Zwoelfer" in research_html() and "Angulation" in research_html()
    assert "track the skier" in overview_html(None)
