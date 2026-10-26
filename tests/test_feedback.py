"""Feedback evidence and cloud boundary tests; no paid calls or credential access."""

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

from skianalys.core.annotations import Drawing
from skianalys.core.clipdata import ClipData
from skianalys.core.feedback.analysis import (
    cloud_segments,
    fingerprint,
    make_report,
    prepare_evidence,
    request_estimate,
    sample_frames,
)
from skianalys.core.feedback.knowledge import catalogue, entries, sources
from skianalys.core.feedback.models import (
    DEFAULT_MODEL,
    CoachPriority,
    CoachSummary,
    EvidenceReference,
    FeedbackContext,
    FeedbackReport,
    SavedFeedback,
    VisualBatch,
    VisualFinding,
)
from skianalys.core.feedback.provider import (
    FrameInput,
    OpenAIProvider,
    crop_skier,
    friendly_error,
    jpeg_data_url,
)
from skianalys.core.feedback.storage import feedback_path, load_feedback, save_feedback
from skianalys.core.feedback.validation import (
    merge_findings,
    select_priorities,
    validate_findings,
    validate_summary,
)
from skianalys.core.markers import Marker
from skianalys.core.pose.skeleton import BODY_CORE, L_KNEE
from skianalys.core.pose.track import DETECTED, PoseTrack
from skianalys.core.runinfo import RunInfo
from skianalys.ui.feedback_view import evidence_html, overview_html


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
        markers=[Marker("edge", frame, track.times[frame]) for frame in (0, 45, 90, 135, 180)],
    )
    context = FeedbackContext(discipline="GS", start_frame=0, end_frame=180, view="front_rear")
    return path, track, data, context


@pytest.fixture
def report(inputs):
    path, track, data, context = inputs
    return make_report(path, track, data, track.times, context, DEFAULT_MODEL)


def visual(report, **changes):
    refs = [
        EvidenceReference(segment_id=e.id, frames=e.sample_frames[2:4]) for e in report.evidence[:3]
    ]
    payload = dict(
        knowledge_id="transition",
        kind="improvement",
        confidence="high",
        title="Abrupt rise between turns",
        observation="The torso rises and the legs extend abruptly between these marked turns.",
        why_it_matters="Rising abruptly unweights the skis late and delays the next edge change.",
        cue="Flow low into the next turn.",
        drill="Linked medium turns keeping the head at the same height through transitions.",
        view="front_rear",
        skis_visible=True,
        references=refs,
        limitations=[],
    )
    payload.update(changes)
    return VisualFinding(**payload)


def test_catalogue_has_dossier_and_no_orphan_sources():
    assert len(sources()) >= 10
    assert "Zwoelfer" in sources()["zwoelfer2023"]["title"]
    for entry in entries().values():
        assert set(entry["sources"]) <= sources().keys()
        assert entry["cue"] and entry["counterexamples"]
    assert catalogue()["digest"]


def test_vfr_sampling_uses_timestamps_and_keeps_boundaries():
    times = np.r_[np.arange(70) * 0.001, np.arange(1, 32) * 0.1]
    selected = sample_frames(times, 0, 100)
    assert selected[0] == 0 and selected[-1] == 100
    assert len([f for f in selected if f >= 70]) >= 10
    assert len(selected) <= 12


def test_marked_turns_and_durations(report):
    assert len(report.evidence) == 4
    assert {e.boundary for e in report.evidence} == {"marker"}
    assert report.evidence[0].end_time == 1.5
    assert report.evidence[0].quality.raw_coverage == 1
    assert report.evidence[0].quality.assessment == "Supported"
    assert [m.id for m in report.evidence[0].measurements] == ["duration"]


def test_partial_turns_are_windows(inputs):
    _, track, data, context = inputs
    context = context.model_copy(update={"start_frame": 10, "end_frame": 165})
    spans = prepare_evidence(track, data, track.times, context)
    assert spans[0].start_frame == 10 and spans[-1].end_frame == 165
    assert spans[0].boundary == spans[-1].boundary == "window"
    assert len([e for e in spans if e.boundary == "marker"]) == 2


@pytest.mark.parametrize("view", ["side", "mixed"])
def test_no_lateral_auto_turns_or_measurements_in_unsuitable_view(inputs, view):
    _, track, _, context = inputs
    context = context.model_copy(update={"view": view})
    data = ClipData()
    spans = prepare_evidence(track, data, track.times, context)
    assert {s.boundary for s in spans} == {"window"}
    assert all(m.id not in ("inclination", "angulation") for s in spans for m in s.measurements)
    if view == "mixed":
        assert all(s.quality.assessment == "Tentative" for s in spans)


def test_front_view_uses_body_estimates_not_edge_changes(inputs):
    _, track, _, context = inputs
    spans = prepare_evidence(track, ClipData(), track.times, context)
    assert any(s.boundary == "body_transition" for s in spans)
    assert all(s.boundary != "marker" for s in spans)


def test_raw_provenance_survives_interpolation(inputs):
    _, track, data, context = inputs
    track.scores[20:22, BODY_CORE] = 0
    spans = prepare_evidence(track, data, track.times, context)
    assert spans[0].quality.interpolated_share > 0
    assert spans[0].quality.raw_coverage < 1


def test_long_gap_and_bad_geometry_cannot_be_supported(inputs):
    _, track, data, context = inputs
    track.scores[10:30] = 0
    track.keypoints[60:75, L_KNEE] += 5000
    spans = prepare_evidence(track, data, track.times, context)
    assert spans[0].quality.max_gap_seconds > 0.6
    assert spans[0].quality.assessment != "Supported"
    assert spans[1].quality.geometry_coverage < 0.9
    assert spans[1].quality.assessment != "Supported"


def test_missing_video_time_is_a_gap_even_when_endpoint_detections_are_good(inputs):
    _, track, data, context = inputs
    times = track.times.copy()
    times[60:] += 1.0
    spans = prepare_evidence(track, data, times, context)
    assert spans[1].quality.raw_coverage == 1
    assert spans[1].quality.max_gap_seconds > 0.9
    assert spans[1].quality.assessment != "Supported"


def test_no_pose_is_not_a_technical_fault(inputs):
    _, track, data, context = inputs
    track.scores[:] = 0
    track.source[:] = 0
    spans = prepare_evidence(track, data, track.times, context)
    assert all(s.quality.assessment == "Not assessable" for s in spans)


def test_lean_needs_vertical_and_knees_keep_angle_definition(inputs):
    _, track, data, context = inputs
    data.drawings.append(Drawing("vertical", [(1, 10), (1, 1)], frame=0))
    spans = prepare_evidence(track, data, track.times, context)
    assert {m.id for m in spans[0].measurements} == {"duration", "inclination", "angulation"}
    side = prepare_evidence(track, data, track.times, context.model_copy(update={"view": "side"}))
    knees = [m for m in side[0].measurements if m.id.startswith("knee_")]
    assert len(knees) == 4
    assert all("180 means straight" in m.definition for m in knees)


def test_invalid_track_and_timestamps_fail(inputs):
    _, track, data, context = inputs
    with pytest.raises(ValueError):
        prepare_evidence(track, data, track.times[:-1], context)
    times = track.times.copy()
    times[20] = times[19]
    with pytest.raises(ValueError):
        prepare_evidence(track, data, times, context)


def test_fingerprint_tracks_inputs_but_ignores_identity_and_garmin(inputs):
    path, track, data, context = inputs
    initial = fingerprint(path, track, data, track.times, context, DEFAULT_MODEL)
    data.run.athlete = "Changed private identity"
    assert fingerprint(path, track, data, track.times, context, DEFAULT_MODEL) == initial
    data.markers[0].frame = 1
    assert fingerprint(path, track, data, track.times, context, DEFAULT_MODEL) != initial
    data.markers[0].frame = 0
    track.scores[1, L_KNEE] = 0.1
    assert fingerprint(path, track, data, track.times, context, DEFAULT_MODEL) != initial


def test_validate_and_rank_repeated_observations(report):
    accepted, rejected = validate_findings(
        VisualBatch(findings=[visual(report)]), report, {s.id for s in report.evidence}
    )
    assert not rejected and accepted[0].assessment == "Supported"
    report.findings = accepted
    select_priorities(report)
    assert report.priority_ids == [accepted[0].id]
    assert accepted[0].source_ids == entries()["transition"]["sources"]


def test_model_advice_is_kept_and_research_context_follows_discipline(report):
    request = VisualBatch(findings=[visual(report, knowledge_id="leg_coordination")])
    eligible = {s.id for s in report.evidence}
    gs, _ = validate_findings(request, report, eligible)
    report.context.discipline = "SL"
    sl, _ = validate_findings(request, report, eligible)
    assert "GS often" in gs[0].explanation
    assert "SL commonly" in sl[0].explanation
    assert sl[0].title == "Abrupt rise between turns"
    assert sl[0].cue == "Flow low into the next turn."
    assert sl[0].why_it_matters.startswith("Rising abruptly")


def test_coaching_language_is_not_mistaken_for_measurement(report):
    finding = visual(
        report,
        knowledge_id="outside_ski",
        kind="strength",
        observation="A clear strength: you pressure the outside ski early and build edge angle "
        "before the gate in turn 2 and turn 3.",
        cue="Keep standing on the outside ski as the forces build.",
    )
    accepted, rejected = validate_findings(
        VisualBatch(findings=[finding]), report, {s.id for s in report.evidence}
    )
    assert accepted and not rejected
    assert accepted[0].kind == "strength"


def test_confidence_controls_the_evidence_label(report):
    accepted, _ = validate_findings(
        VisualBatch(findings=[visual(report, confidence="medium")]),
        report,
        {s.id for s in report.evidence},
    )
    assert accepted[0].assessment == "Tentative"


@pytest.mark.parametrize(
    "change",
    [
        {"knowledge_id": "fabricated-paper"},
        {"observation": "The skier risks an ACL tear with this knee position."},
        {"observation": "The knee reaches 87 degrees during the turn."},
        {"why_it_matters": "This costs about 0.3 s per gate over the whole run."},
        {"cue": "Push with 300 N more on the outside ski."},
        {"drill": "Lean the body 15° further inside on every turn."},
        {"view": "side"},
        {"references": [EvidenceReference(segment_id="missing", frames=[2])]},
        {"references": [EvidenceReference(segment_id="segment-1", frames=[500])]},
        {
            "references": [
                EvidenceReference(
                    segment_id="segment-1", frames=[0], measurement_ids=["ground_force"]
                )
            ]
        },
    ],
)
def test_reject_unsupported_claims_and_invalid_references(report, change):
    accepted, rejected = validate_findings(
        VisualBatch(findings=[visual(report, **change)]), report, {s.id for s in report.evidence}
    )
    assert accepted == [] and rejected == 1


def test_timing_needs_manual_boundaries_and_ski_findings_need_visible_skis(report):
    finding = visual(report, knowledge_id="rhythm")
    report.evidence[0].boundary = "body_transition"
    assert (
        validate_findings(VisualBatch(findings=[finding]), report, {s.id for s in report.evidence})[
            1
        ]
        == 1
    )
    finding = visual(report, knowledge_id="redirection", skis_visible=False)
    assert (
        validate_findings(VisualBatch(findings=[finding]), report, {s.id for s in report.evidence})[
            1
        ]
        == 1
    )


def test_mixed_views_and_visual_leg_roles_remain_tentative(report):
    report.context.view = "mixed"
    accepted, _ = validate_findings(
        VisualBatch(findings=[visual(report)]), report, {s.id for s in report.evidence}
    )
    assert accepted[0].assessment == "Tentative"
    report.context.view = "front_rear"
    finding = visual(report, observation="The outside leg shortens visibly through these turns.")
    accepted, _ = validate_findings(
        VisualBatch(findings=[finding]), report, {s.id for s in report.evidence}
    )
    assert accepted[0].assessment == "Tentative"


def test_overlapping_windows_do_not_establish_recurrence(report):
    report.findings, _ = validate_findings(
        VisualBatch(findings=[visual(report)]), report, {s.id for s in report.evidence}
    )
    for previous, span in zip(report.evidence, report.evidence[1:], strict=False):
        span.boundary = "window"
        span.start_frame = previous.end_frame - 5
    select_priorities(report)
    assert report.priority_ids == []


def test_separate_windows_count_as_repeated_evidence(report):
    for span in report.evidence:
        span.boundary = "window"
    report.findings, _ = validate_findings(
        VisualBatch(findings=[visual(report)]), report, {s.id for s in report.evidence}
    )
    select_priorities(report)
    assert report.priority_ids == [report.findings[0].id]


def test_later_batches_merge_into_one_finding_per_topic(report):
    eligible = {s.id for s in report.evidence}

    def batch(*findings):
        return validate_findings(VisualBatch(findings=list(findings)), report, eligible)[0]

    def refs(*spans):
        return [EvidenceReference(segment_id=s.id, frames=s.sample_frames[2:4]) for s in spans]

    first, second, third, fourth = report.evidence
    earlier = batch(visual(report, confidence="medium", references=refs(first, second)))
    later = batch(
        visual(report, title="Rise breaks the rhythm", references=refs(third, fourth)),
        visual(report, kind="strength", title="Calm upper body", references=refs(third)),
        visual(report, title="A second, separate rise", references=refs(fourth)),
    )
    merged = merge_findings(earlier, later)
    assert len(merged) == 3
    rise = merged[0]
    assert rise.id == earlier[0].id and rise.title == "Rise breaks the rhythm"
    assert [r.segment_id for r in rise.references] == [s.id for s in report.evidence]
    assert rise.assessment == "Tentative"
    assert {f.title for f in merged[1:]} == {"Calm upper body", "A second, separate rise"}
    assert merge_findings(merged, later[:1]) == merged
    assert len(merge_findings([], later)) == 3


def coached(report):
    batch = VisualBatch(
        findings=[
            visual(report),
            visual(
                report,
                knowledge_id="hands_poles",
                kind="strength",
                title="Quiet, forward hands",
                observation="Both hands stay forward and in view through every transition.",
            ),
        ]
    )
    report.findings, _ = validate_findings(batch, report, {s.id for s in report.evidence})
    report.status = "complete"
    return report.findings


def test_summary_keeps_only_real_findings_of_the_right_kind(report):
    fault, strength = coached(report)
    summary = CoachSummary(
        overall="You ski with quiet hands, but your transitions interrupt the flow of the run.",
        priorities=[
            CoachPriority(finding_id=fault.id, reason="It shapes every turn.", focus_cue="Flow"),
            CoachPriority(finding_id="invented", reason="Not a finding at all.", focus_cue="Nope"),
            CoachPriority(finding_id=strength.id, reason="A strength, no fault.", focus_cue="Nope"),
        ],
        strength_ids=[strength.id, fault.id, "invented"],
        next_run_plan=["Flow low through the first three gates.", "Gain 2 m of height."],
    )
    checked = validate_summary(summary, report)
    assert [p.finding_id for p in checked.priorities] == [fault.id]
    assert checked.strength_ids == [strength.id]
    assert checked.next_run_plan == ["Flow low through the first three gates."]
    assert (
        validate_summary(
            summary.model_copy(update={"overall": "You lose 0.4 s in every transition here."}),
            report,
        )
        is None
    )
    report.summary = checked
    select_priorities(report)
    assert report.priority_ids == [fault.id] and report.strength_ids == [strength.id]
    FeedbackReport.model_validate(report.model_dump())


def test_overview_leads_with_the_coach_summary(report):
    fault, strength = coached(report)
    report.summary = CoachSummary(
        overall="You ski with quiet hands, but your transitions interrupt the flow of the run.",
        priorities=[
            CoachPriority(finding_id=fault.id, reason="It shapes every turn.", focus_cue="Flow low")
        ],
        strength_ids=[strength.id],
        next_run_plan=["Flow low through the first gates."],
    )
    html = overview_html(report)
    assert html.index("Coach's summary") < html.index("Work on first") < html.index("Strengths")
    assert "1. Abrupt rise between turns" in html and "Flow low" in html
    assert "Plan for your next run" in html and "Quiet, forward hands" in html


def test_report_from_before_the_coach_prompt_still_loads(report):
    fault, _ = coached(report)
    payload = report.model_dump()
    for finding in payload["findings"]:
        del finding["why_it_matters"], finding["confidence"]
        finding["pattern"] = "inconsistent"
    del payload["summary"]
    old = FeedbackReport.model_validate(payload)
    assert old.findings[0].confidence == "medium"
    assert "Why it matters" in overview_html(old)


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


def test_damaged_cross_references_fail_on_load(report):
    accepted, _ = validate_findings(
        VisualBatch(findings=[visual(report)]), report, {s.id for s in report.evidence}
    )
    report.findings = accepted
    payload = report.model_dump()
    payload["findings"][0]["references"][0]["segment_id"] = "missing"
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


def test_request_estimate_matches_send_plan(report):
    images, batches, cost = request_estimate(report, DEFAULT_MODEL)
    assert images == sum(len(s.sample_frames) + 1 for s in cloud_segments(report))
    assert batches == 1 and "USD" in cost
    assert "depends" in request_estimate(report, "custom-vision-model")[2]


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


def test_summary_request_sends_findings_as_text_only(monkeypatch, report):
    fault, _ = coached(report)
    result = CoachSummary(
        overall="You ski with quiet hands, but your transitions interrupt the flow of the run.",
        priorities=[
            CoachPriority(finding_id=fault.id, reason="It shapes every turn.", focus_cue="Flow low")
        ],
        strength_ids=[],
        next_run_plan=[],
    )
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return completed_response(result.model_dump_json())

    monkeypatch.setattr(
        "openai.AsyncOpenAI",
        lambda **kwargs: AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        ),
    )
    parsed, model, usage = asyncio.run(OpenAIProvider("test-key", DEFAULT_MODEL).summarise(report))
    assert parsed == result and usage == (100, 50)
    (payload,) = requests
    assert payload["text"]["format"]["name"] == "CoachSummary"
    assert payload["store"] is False
    content = payload["input"][0]["content"]
    assert [part["type"] for part in content] == ["input_text"]
    assert fault.id in content[0]["text"] and "Private athlete" not in content[0]["text"]


def test_real_sdk_request_and_structured_response_are_valid_without_network(monkeypatch, report):
    requests = []
    result = VisualBatch(findings=[visual(report)])

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["store"] is False
        assert "Private athlete" not in request.content.decode()
        assert payload["text"]["format"]["type"] == "json_schema"
        return completed_response(result.model_dump_json())

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        )

    monkeypatch.setattr("openai.AsyncOpenAI", client)
    frame = FrameInput("segment-1", 0, 0, jpeg_data_url(np.zeros((96, 160, 3), np.uint8), 768))
    parsed, model, usage = asyncio.run(
        OpenAIProvider("test-key", DEFAULT_MODEL).analyse(
            report,
            report.evidence,
            [frame],
        )
    )
    assert parsed == result and model == DEFAULT_MODEL and usage == (100, 50)
    assert len(requests) == 1


def test_error_messages_do_not_echo_credentials():
    secret = "sk-secret-test-do-not-echo"
    assert secret not in friendly_error(ValueError(secret))
    assert "key" in friendly_error(SimpleNamespace(status_code=401))


def test_rendering_escapes_model_prose_and_displays_complete_explanations(report):
    report.findings, _ = validate_findings(
        VisualBatch(
            findings=[
                visual(
                    report,
                    observation="The torso <script>alert('x')</script> rises through transitions.",
                )
            ]
        ),
        report,
        {s.id for s in report.evidence},
    )
    html = overview_html(report, outdated=True)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Rebuild the evidence" in html
    assert "Try next run" in html
    assert "Missing evidence is not a technical fault" in evidence_html(report)


def test_mixed_view_coaching_survives_but_side_comparison_does_not(report):
    report.context.view = "mixed"
    diagnostics = {}
    accepted, rejected = validate_findings(
        VisualBatch(
            findings=[
                visual(report, view="mixed"),
                visual(report, view="mixed", knowledge_id="asymmetry"),
            ]
        ),
        report,
        {s.id for s in report.evidence},
        diagnostics,
    )
    assert len(accepted) == 1 and accepted[0].assessment == "Tentative"
    assert rejected == 1 and sum(diagnostics.values()) == 1
    report.findings = accepted
    assert "Try next run" in overview_html(report)


def test_cited_frame_is_not_rejected_as_invented_measurement(report):
    frame = report.evidence[0].sample_frames[2]
    accepted, rejected = validate_findings(
        VisualBatch(
            findings=[visual(report, observation=f"At frame {frame} the torso rises abruptly.")]
        ),
        report,
        {s.id for s in report.evidence},
    )
    assert accepted and not rejected
    assert "linked frame" in accepted[0].observation


def test_local_and_empty_ai_reports_are_readable(report):
    local = overview_html(report)
    assert "Quick review" in local and "Typical turn duration" in local
    report.status = "complete"
    empty = overview_html(report)
    assert "No reliable coaching observations" in empty and "Quick review" in empty
    report.rejected_findings = 2
    report.rejection_reasons = {"Missing video evidence": 2}
    assert "returned 2 observations" in overview_html(report)
    assert "Missing video evidence: 2" in evidence_html(report)


def test_incomplete_sdk_output_is_actionable_without_retry(monkeypatch, report):
    from skianalys.core.feedback.provider import AnalysisResponseError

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
                            {"type": "output_text", "text": '{"findings": [', "annotations": []}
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
    with pytest.raises(AnalysisResponseError) as exc:
        asyncio.run(OpenAIProvider("test-key", DEFAULT_MODEL).analyse(report, report.evidence, []))
    assert "shorter range" in friendly_error(exc.value) and len(calls) == 1
