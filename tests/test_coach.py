"""AI coaching: key frames, the request, and checking the AI's output; no paid calls."""

import asyncio
import json

import httpx
import numpy as np
import pytest
from openai import AsyncOpenAI
from test_biomech import run_of, turning
from test_feedback import completed_response

from skianalys.core.feedback.biomech.report import measured_report
from skianalys.core.feedback.coach import (
    COACH_PROMPT,
    MAX_COACH_TOKENS,
    AiCoaching,
    AiItem,
    athlete_side,
    candidates,
    clean,
    key_frames,
    request_content,
    validate,
)
from skianalys.core.feedback.models import DEFAULT_MODEL
from skianalys.core.feedback.provider import OpenAIProvider


@pytest.fixture(scope="module")
def run():
    return run_of(turning(inside_hand=0.0, outside_hand=0.9))


@pytest.fixture(scope="module")
def measured(run):
    return measured_report(run, "SL")


def ai_item(**changes):
    fields = dict(
        element="hands",
        candidate_id="F1",
        title="Inside hand drops at the apex",
        observation="The inside hand sits at hip level at every apex in turns 2 and 3.",
        biomechanics="A low inside hand drags the inside shoulder down and banks the trunk.",
        cue="Inside glove forward and up.",
        drill="Pole held across the front while carving.",
        progression="Pole-in-front carving, then course.",
        turns=[2, 3],
        confidence="high",
    )
    fields.update(changes)
    return AiItem(**fields)


def coaching(**changes):
    fields = dict(
        facing="away_from_camera",
        summary="You ski with strong inclination; the inside hand is the main limiter here.",
        work_on=[ai_item(), ai_item(element="edge_build", candidate_id="F2", title="Edge earlier")],
        strengths=[ai_item(element="transition", candidate_id="S1", title="Quick release")],
        next_run_focus="Inside glove forward through every apex.",
        reviews=[],
    )
    fields.update(changes)
    return AiCoaching(**fields)


def test_key_frames_show_the_evidence_turns_in_three_phases(run, measured):
    frames = key_frames(run, measured, max_turns=4)
    turns = sorted({f.turn for f in frames if f.phase != "context"})
    assert len(turns) == 4
    assert set(measured.work_on[0].turns[:2]) <= set(turns)
    for turn in turns:
        phases = [f for f in frames if f.turn == turn and f.phase != "context"]
        assert [p.phase for p in phases] == ["initiation", "apex", "completion"]
        assert phases[0].frame < phases[1].frame < phases[2].frame
    assert len([f for f in frames if f.phase == "context"]) == 2


def test_request_is_json_then_labelled_images(run, measured):
    frames = key_frames(run, measured, max_turns=2)
    images = [(f, f.frame / 50, "data:image/jpeg;base64,AAAA") for f in frames]
    content = request_content(run, measured, "SL", "Steep pitch", images)
    data = json.loads(content[0]["text"])
    assert data["course_context"] == "Steep pitch"
    assert [c["id"] for c in data["candidates"]] == list(candidates(measured))
    assert {k["id"] for k in data["knowledge"]} >= {"hands", "carving", "pole_plant"}
    assert len(content) == 1 + 2 * len(frames)
    assert "Turn" in content[1]["text"] and content[2]["type"] == "input_image"


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Your angulation reaches 45° at the apex.", False),
        ("Your angulation is lower than on the other side.", True),
        ("This posture risks an ACL injury.", False),
        ("You lose 0.3 s in every turn.", False),
    ],
)
def test_clean_drops_unmeasured_numbers_and_medical_claims(text, kept):
    result, changed = clean(text, {"deg": [33.0], "torso length": [0.32], "s": [0.82]})
    assert (result == text) is kept and changed is not kept


def test_clean_keeps_measured_numbers():
    text = "Angulation at apex is 33° and the inside hand sits at 0.32 torso lengths."
    assert clean(text, {"deg": [33.04], "torso length": [0.318]}) == (text, False)
    assert clean("The hand sits at 33 torso lengths.", {"deg": [33.0]})[1]


def test_validated_report_carries_measurements_and_sides(run, measured):
    report = validate(coaching(), measured, run, "SL")
    first = report.work_on[0]
    assert report.source == "ai" and first.element == "hands"
    assert first.evidence == measured.work_on[0].evidence
    assert first.confidence == "high"
    assert not {i.element for i in report.work_on} & {i.element for i in report.strengths}


def test_unknown_elements_and_turns_are_dropped_and_measured_items_fill_in(run, measured):
    ai = coaching(
        work_on=[
            ai_item(element="aerodynamics"),
            ai_item(element="carving", candidate_id="", turns=[2, 999]),
        ]
    )
    report = validate(ai, measured, run, "SL")
    assert [i.element for i in report.work_on][0] == "carving"
    carving = report.work_on[0]
    assert carving.confidence == "medium" and carving.evidence == [] and carving.turns == [2]
    assert len(report.work_on) == 2 and report.work_on[1] == measured.work_on[0]


def test_an_invented_number_lowers_confidence(run, measured):
    ai = coaching(
        work_on=[
            ai_item(observation="The inside hand drops at the apex. You lose 0.4 s per gate."),
            ai_item(element="edge_build", candidate_id="F2"),
        ]
    )
    first = validate(ai, measured, run, "SL").work_on[0]
    assert "0.4 s" not in first.observation and first.confidence == "medium"


@pytest.mark.parametrize(
    ("screen", "facing", "athlete"),
    [
        ("right-leaning turns", "away_from_camera", "right turns"),
        ("right-leaning turns", "toward_camera", "left turns"),
        ("left-leaning turns", "unclear", "left-leaning turns"),
    ],
)
def test_screen_sides_become_the_athletes_own(screen, facing, athlete):
    assert athlete_side(screen, facing) == athlete


def test_schema_forces_things_to_work_on_and_strengths():
    with pytest.raises(ValueError):
        coaching(work_on=[ai_item()])
    with pytest.raises(ValueError):
        coaching(strengths=[])


def test_one_strict_request_without_network(monkeypatch, run, measured):
    requests = []
    result = coaching()

    def handle(request):
        requests.append(json.loads(request.content))
        return completed_response(result.model_dump_json())

    monkeypatch.setattr(
        "openai.AsyncOpenAI",
        lambda **kwargs: AsyncOpenAI(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
        ),
    )
    frames = key_frames(run, measured, max_turns=2)
    content = request_content(
        run, measured, "SL", "", [(f, 0.0, "data:image/jpeg;base64,AAAA") for f in frames]
    )
    parsed, model, usage = asyncio.run(
        OpenAIProvider("test-key", DEFAULT_MODEL).complete(
            COACH_PROMPT, content, AiCoaching, MAX_COACH_TOKENS
        )
    )
    assert parsed == result and usage == (100, 50)
    (payload,) = requests
    assert payload["text"]["format"]["name"] == "AiCoaching" and payload["store"] is False
    assert payload["model"] == "gpt-6-luna"
    images = [p for p in payload["input"][0]["content"] if p["type"] == "input_image"]
    assert len(images) == len(frames)
    assert np.isfinite(
        json.loads(payload["input"][0]["content"][0]["text"])["turns"][0]["duration_s"]
    )
