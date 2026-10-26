"""Versioned feedback contracts; video measurements retain their provenance."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
ANALYSIS_VERSION = "4"
PROMPT_VERSION = "3"
DEFAULT_MODEL = "gpt-6-astra"
View = Literal["front_rear", "side", "mixed"]
Assessment = Literal["Supported", "Tentative", "Not assessable"]
Confidence = Literal["high", "medium", "low"]
Kind = Literal["strength", "improvement"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FeedbackContext(Record):
    discipline: Literal["GS", "SL"]
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    view: View = "mixed"
    course_context: str = Field(default="", max_length=500)
    comparable_turns: bool = False

    @model_validator(mode="after")
    def ordered(self):
        if self.end_frame <= self.start_frame:
            raise ValueError("Choose at least two video frames.")
        return self


class EvidenceQuality(Record):
    raw_coverage: float = Field(ge=0, le=1)
    interpolated_share: float = Field(ge=0, le=1)
    max_gap_seconds: float = Field(ge=0)
    geometry_coverage: float = Field(ge=0, le=1)
    assessment: Assessment
    reasons: list[str] = Field(default_factory=list)


class Measurement(Record):
    id: str
    name: str
    value: float
    unit: str
    definition: str


class FeedbackEvidence(Record):
    id: str
    label: str
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    boundary: Literal["marker", "body_transition", "window"]
    screen_side: Literal["left", "right", "unknown"] = "unknown"
    sample_frames: list[int]
    sample_times: dict[int, float] = Field(default_factory=dict)
    quality: EvidenceQuality
    measurements: list[Measurement] = Field(default_factory=list)
    gate_times: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self):
        if self.start_frame < 0 or self.end_frame <= self.start_frame:
            raise ValueError("Invalid sequence frame range.")
        if self.start_time < 0 or self.end_time <= self.start_time:
            raise ValueError("Invalid sequence time range.")
        if (
            not self.sample_frames
            or self.sample_frames != sorted(set(self.sample_frames))
            or any(not self.start_frame <= frame <= self.end_frame for frame in self.sample_frames)
        ):
            raise ValueError("Invalid sampled frames.")
        if len({m.id for m in self.measurements}) != len(self.measurements):
            raise ValueError("Duplicate measurement identifiers.")
        if self.sample_times and set(self.sample_times) != set(self.sample_frames):
            raise ValueError("Sample timestamps do not match sampled frames.")
        return self


class EvidenceReference(Record):
    segment_id: str = Field(min_length=1, max_length=80)
    frames: list[int] = Field(min_length=1, max_length=12)
    measurement_ids: list[str] = Field(default_factory=list, max_length=12)


class VisualFinding(Record):
    """The model coaches from what it sees, never from invented measurements or citations."""

    knowledge_id: str = Field(min_length=1, max_length=80)
    kind: Kind
    confidence: Confidence
    title: str = Field(min_length=4, max_length=90)
    observation: str = Field(min_length=12, max_length=700)
    why_it_matters: str = Field(min_length=12, max_length=400)
    cue: str = Field(min_length=4, max_length=160)
    drill: str = Field(min_length=12, max_length=400)
    view: View
    skis_visible: bool
    references: list[EvidenceReference] = Field(min_length=1, max_length=8)
    limitations: list[str] = Field(max_length=5)


class VisualBatch(Record):
    findings: list[VisualFinding] = Field(max_length=16)


class FeedbackFinding(Record):
    id: str
    knowledge_id: str
    pattern: str = ""  # reports before PROMPT_VERSION 3
    kind: Kind
    confidence: Confidence = "medium"
    title: str
    observation: str
    why_it_matters: str = ""
    explanation: str
    cue: str
    drill: str
    assessment: Assessment
    limitations: list[str]
    references: list[EvidenceReference]
    source_ids: list[str]


class CoachPriority(Record):
    finding_id: str = Field(min_length=1, max_length=40)
    reason: str = Field(min_length=12, max_length=400)
    focus_cue: str = Field(min_length=4, max_length=160)


class CoachSummary(Record):
    """Whole-run synthesis written from the validated findings only."""

    overall: str = Field(min_length=20, max_length=900)
    priorities: list[CoachPriority] = Field(max_length=3)
    strength_ids: list[str] = Field(max_length=3)
    next_run_plan: list[str] = Field(max_length=3)


class FeedbackReport(Record):
    version: Literal[1] = SCHEMA_VERSION
    context: FeedbackContext
    fingerprint: str
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    model: str = "local"
    analysis_version: str = ANALYSIS_VERSION
    prompt_version: str = PROMPT_VERSION
    knowledge_version: str
    evidence: list[FeedbackEvidence]
    findings: list[FeedbackFinding] = Field(default_factory=list)
    priority_ids: list[str] = Field(default_factory=list, max_length=3)
    strength_ids: list[str] = Field(default_factory=list, max_length=3)
    summary: CoachSummary | None = None
    completed_batches: int = 0
    total_batches: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rejected_findings: int = 0
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    status: Literal["local", "partial", "complete"] = "local"

    @model_validator(mode="after")
    def consistent(self):
        spans = {span.id: span for span in self.evidence}
        ids = {finding.id for finding in self.findings}
        if len(spans) != len(self.evidence) or len(ids) != len(self.findings):
            raise ValueError("Duplicate report identifiers.")
        if not set(self.priority_ids + self.strength_ids) <= ids:
            raise ValueError("Summary references a missing finding.")
        if (
            self.summary
            and not {
                *(p.finding_id for p in self.summary.priorities),
                *self.summary.strength_ids,
            }
            <= ids
        ):
            raise ValueError("Coach summary references a missing finding.")
        for finding in self.findings:
            if not finding.references:
                raise ValueError("A finding must cite evidence.")
            for ref in finding.references:
                span = spans.get(ref.segment_id)
                if span is None or not set(ref.frames) <= set(span.sample_frames):
                    raise ValueError("A finding references missing evidence frames.")
        if not 0 <= self.completed_batches <= self.total_batches:
            raise ValueError("Invalid batch progress.")
        return self


class SavedFeedback(Record):
    version: Literal[1] = SCHEMA_VERSION
    context: FeedbackContext
    report: FeedbackReport | None = None
    partial_report: FeedbackReport | None = None
    analysis_error: str = ""
    error_fingerprint: str = ""
