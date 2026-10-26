"""Saved feedback: the analysis setup, per-turn measurements and the coaching reports.

Version 2 replaced the image-batch findings of version 1 with measured biomechanics and
one coaching report; a version 1 file keeps its setup and asks for a new analysis.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 2
ANALYSIS_VERSION = "5"
PROMPT_VERSION = "4"
DEFAULT_MODEL = "gpt-6-luna"
# The latest models, offered in AI settings: id -> (USD per 1M input tokens, per 1M output
# tokens, note). Prices as listed on 26 Oct 2026. Any other model can still be typed in;
# its cost is then not estimated.
MODELS = {
    "gpt-6-luna": (0.10, 0.50, "fast and cheapest"),
    "gpt-6.1-sol": (2.0, 10.0, "balanced"),
    "gpt-6-astra": (10.0, 50.0, "strongest"),
}
View = Literal["auto", "frontal", "side"]
Confidence = Literal["high", "medium", "low"]
Facing = Literal["", "toward_camera", "away_from_camera", "changes", "unclear"]
MAX_WORK_ON, MAX_STRENGTHS = 3, 2


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FeedbackContext(Record):
    discipline: Literal["GS", "SL"]
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    view: View = "auto"  # "auto": decided per turn from the skeleton
    course_context: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def ordered(self):
        if self.end_frame <= self.start_frame:
            raise ValueError("Choose at least two video frames.")
        return self


class Measured(Record):
    feature: str
    name: str
    value: float
    unit: str
    scope: str  # "all turns", "left-leaning turns", "right-leaning turns", "turn spread"
    count: int


class CoachItem(Record):
    element: str
    kind: Literal["fault", "strength"]
    title: str
    observation: str
    biomechanics: str
    cue: str
    drill: str = ""
    progression: str = ""
    evidence: list[Measured] = Field(default_factory=list)
    turns: list[int] = Field(default_factory=list)  # turn numbers that show it
    confidence: Confidence = "medium"
    relative: bool = False  # the athlete's weakest/strongest area, not clearly a fault/strength
    side: str = ""  # screen side when it concerns one side, e.g. "right-leaning turns"
    sources: list[str] = Field(default_factory=list)


class Coaching(Record):
    source: Literal["measured", "ai"]
    summary: str
    work_on: list[CoachItem] = Field(max_length=MAX_WORK_ON)
    strengths: list[CoachItem] = Field(max_length=MAX_STRENGTHS)
    next_run_focus: str = ""
    # AI only: which way the skier faces the camera (maps screen sides to the athlete's
    # own left/right), and its verdicts on the measured candidates.
    facing: Facing = ""
    notes: list[str] = Field(default_factory=list)


class TurnRow(Record):
    number: int
    start_frame: int
    end_frame: int
    apex_frame: int
    start_time: float
    end_time: float
    side: Literal["left", "right"]  # the way the skier leans on screen
    view: Literal["frontal", "oblique", "side"]
    view_confident: bool
    coverage: float
    values: dict[str, float | None]  # None: not measurable in this turn's view


class FeedbackReport(Record):
    version: Literal[2] = SCHEMA_VERSION
    context: FeedbackContext
    fingerprint: str
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    model: str = "local"
    analysis_version: str = ANALYSIS_VERSION
    prompt_version: str = PROMPT_VERSION
    knowledge_version: str
    boundaries: Literal["markers", "auto"]
    turns: list[TurnRow]
    measured: Coaching
    coaching: Coaching | None = None  # the AI report, once requested
    input_tokens: int = 0
    output_tokens: int = 0

    @model_validator(mode="after")
    def consistent(self):
        numbers = {t.number for t in self.turns}
        for coaching in (self.measured, self.coaching):
            for item in [*coaching.work_on, *coaching.strengths] if coaching else []:
                if not set(item.turns) <= numbers:
                    raise ValueError("A coaching item refers to a missing turn.")
        return self

    @property
    def status(self) -> str:
        return "complete" if self.coaching is not None else "local"


class SavedFeedback(Record):
    version: Literal[2] = SCHEMA_VERSION
    context: FeedbackContext
    report: FeedbackReport | None = None
    analysis_error: str = ""
    error_fingerprint: str = ""
