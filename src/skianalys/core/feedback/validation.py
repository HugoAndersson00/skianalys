"""Validate citations and observability; choose priorities from repeated evidence.

These checks constrain a model's output. They do not verify the truth of visual
observations; independent coach evaluation remains a release requirement.
"""

from __future__ import annotations

import hashlib
import re

from skianalys.core.feedback.knowledge import entries
from skianalys.core.feedback.models import (
    CoachPriority,
    CoachSummary,
    FeedbackFinding,
    FeedbackReport,
    VisualBatch,
)

# Quantities and diagnoses the images cannot support. Ordinary coaching language
# ("pressure the outside ski", "a strength", "more edge angle") is allowed.
UNMEASURED = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:°|º|deg\w*|%|percent|km/?h|kph|mph|m/s|s\b|sec\w*|"
    r"hundredths|tenths|newtons?|n\b|kn\b|kg|cm|mm|m\b|met(?:er|re)s?\b)"
    r"|\b(?:newtons?|injur\w*|acl|mcl|valgus|varus|diagnos\w*|weakness|fatigue|"
    r"sprain\w*|tear|torn)\b|\bthree.dimensional\b|(?:centre|center) of mass",
    re.IGNORECASE,
)


def _observation_text(visual, evidence):
    """Keep valid frame/time citations from being mistaken for invented measurements."""
    frames = {frame for ref in visual.references for frame in ref.frames}
    labels = {
        evidence[r.segment_id].label.lower() for r in visual.references if r.segment_id in evidence
    }
    times = [
        evidence[r.segment_id].sample_times.get(frame)
        for r in visual.references
        if r.segment_id in evidence
        for frame in r.frames
    ]

    def frame_label(match):
        number = int(match.group(1))
        return "the linked frame" if number in frames or number - 1 in frames else match.group()

    def time_label(match):
        number = float(match.group(1))
        return (
            "the linked moment"
            if any(t is not None and abs(t - number) <= 0.06 for t in times)
            else match.group()
        )

    text = re.sub(r"\bframe\s+(\d+)\b", frame_label, visual.observation, flags=re.I)
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:s|seconds?)\b", time_label, text, flags=re.I)
    text = re.sub(
        r"\bturn\s+\d+\b",
        lambda m: "the linked turn" if m.group().lower() in labels else m.group(),
        text,
        flags=re.I,
    )
    return text


def validate_findings(
    batch: VisualBatch,
    report: FeedbackReport,
    segment_ids: set[str],
    diagnostics=None,
):
    knowledge = entries()
    evidence = {e.id: e for e in report.evidence}
    accepted, rejected = [], 0
    for visual in batch.findings:
        entry = knowledge.get(visual.knowledge_id)
        refs = visual.references
        spans = [evidence.get(r.segment_id) for r in refs]
        observation = _observation_text(visual, evidence)
        reason = ""
        prose = (observation, visual.title, visual.why_it_matters, visual.cue, visual.drill)
        if entry is None or report.context.discipline not in entry["disciplines"]:
            reason = "Unknown or inapplicable coaching topic"
        elif any(UNMEASURED.search(text) for text in prose):
            reason = "Unsupported measurement or physical diagnosis"
        elif not all(s is not None and s.id in segment_ids for s in spans):
            reason = "Missing video evidence"
        elif len({r.segment_id for r in refs}) != len(refs):
            reason = "Duplicate sequence references"
        # Mixed views stay Tentative; only side-to-side comparison needs a fixed view.
        elif visual.view not in entry["views"] and not (
            visual.view == "mixed"
            and report.context.view == "mixed"
            and visual.knowledge_id != "asymmetry"
        ):
            reason = "Camera view cannot support this observation"
        valid = not reason
        if valid:
            for ref, span in zip(refs, spans, strict=True):
                if (
                    span.quality.assessment == "Not assessable"
                    or not set(ref.frames) <= set(span.sample_frames)
                    or not set(ref.measurement_ids) <= {m.id for m in span.measurements}
                ):
                    valid = False
                    reason = "Missing or unsuitable evidence frames"
            required = entry["requires"]
            if "skis" in required and not visual.skis_visible:
                valid = False
                reason = "Skis are not visible"
            if "timing" in required and any(s.boundary != "marker" for s in spans):
                valid = False
                reason = "Turn timing needs marked edge changes"
            if "gates" in required and any(not s.gate_times for s in spans):
                valid = False
                reason = "Line feedback needs marked gates"
            if "comparison" in required:
                sides = [s.screen_side for s in spans if s.boundary != "window"]
                if (
                    not report.context.comparable_turns
                    or sides.count("left") < 2
                    or sides.count("right") < 2
                ):
                    valid = False
                    reason = "Asymmetry needs comparable turns on both sides"
            if report.context.view != "mixed" and report.context.view != visual.view:
                valid = False
                reason = "Observation conflicts with the selected camera view"
        if not valid:
            rejected += 1
            if diagnostics is not None:
                diagnostics[reason] = diagnostics.get(reason, 0) + 1
            continue
        limitations = list(
            dict.fromkeys(
                [
                    *visual.limitations,
                    *(reason for s in spans for reason in s.quality.reasons),
                ]
            )
        )
        assessment = "Supported"
        if (
            visual.confidence != "high"
            or report.context.view == "mixed"
            or any(s.quality.assessment != "Supported" for s in spans)
        ):
            assessment = "Tentative"
        if re.search(r"\b(?:inside|outside) (?:leg|knee|hip|ankle)\b", visual.observation, re.I):
            assessment = "Tentative"
            limitations.append(
                "Inside/outside leg roles are visually inferred, not verified labels."
            )
        signature = f"{visual.knowledge_id}:{visual.kind}:{visual.title}:" + ":".join(
            f"{r.segment_id},{r.frames}" for r in refs
        )
        accepted.append(
            FeedbackFinding(
                id=hashlib.sha256(signature.encode()).hexdigest()[:16],
                knowledge_id=visual.knowledge_id,
                kind=visual.kind,
                confidence=visual.confidence,
                title=visual.title.strip() or entry["title"],
                observation=observation,
                why_it_matters=visual.why_it_matters.strip(),
                explanation=(
                    entry["explanation"]
                    + " "
                    + entry.get("discipline_notes", {}).get(report.context.discipline, "")
                ).strip(),
                cue=visual.cue.strip() or entry["cue"],
                drill=visual.drill.strip() or entry["drill"],
                assessment=assessment,
                limitations=limitations,
                references=refs,
                source_ids=entry["sources"],
            )
        )
    return accepted, rejected


CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


def merge_findings(
    existing: list[FeedbackFinding], new: list[FeedbackFinding]
) -> list[FeedbackFinding]:
    """Fold a later batch into earlier findings: batches see different segments of the same
    run, so a repeated topic and kind is one pattern. Findings within a batch stay separate."""
    merged = list(existing)
    by_key = {}
    for index, finding in enumerate(existing):
        by_key.setdefault((finding.knowledge_id, finding.kind), index)
    ids = {f.id for f in existing}
    for finding in new:
        if finding.id in ids:  # a resumed batch
            continue
        # pop: a second finding on the same topic in this batch is a different pattern.
        index = by_key.pop((finding.knowledge_id, finding.kind), None)
        if index is None:
            merged.append(finding)
            continue
        old = merged[index]
        # Keep the better-seen description; the earlier id stays stable.
        base = (
            finding
            if CONFIDENCE_RANK[finding.confidence] > CONFIDENCE_RANK[old.confidence]
            else old
        )
        segments = {r.segment_id for r in old.references}
        merged[index] = base.model_copy(
            update={
                "id": old.id,
                "references": old.references
                + [r for r in finding.references if r.segment_id not in segments],
                "limitations": list(dict.fromkeys(old.limitations + finding.limitations)),
                "assessment": (
                    "Supported"
                    if old.assessment == finding.assessment == "Supported"
                    else "Tentative"
                ),
            }
        )
    return merged


def validate_summary(summary: CoachSummary, report: FeedbackReport) -> CoachSummary | None:
    """Keep only references to accepted findings; drop prose that invents quantities."""
    if UNMEASURED.search(summary.overall):
        return None
    kinds = {f.id: f.kind for f in report.findings}
    priorities: list[CoachPriority] = []
    for item in summary.priorities:
        if (
            kinds.get(item.finding_id) == "improvement"
            and item.finding_id not in {p.finding_id for p in priorities}
            and not UNMEASURED.search(item.reason + " " + item.focus_cue)
        ):
            priorities.append(item)
    strengths = [key for key in dict.fromkeys(summary.strength_ids) if kinds.get(key) == "strength"]
    plan = [step for step in summary.next_run_plan if step.strip() and not UNMEASURED.search(step)]
    return CoachSummary(
        overall=summary.overall,
        priorities=priorities[:3],
        strength_ids=strengths[:3],
        next_run_plan=plan[:3],
    )


def _independent(spans) -> int:
    """Count sequences that do not overlap; overlapping time windows count once."""
    count, end = 0, -1
    for span in sorted(spans, key=lambda s: s.start_frame):
        if span.start_frame >= end:
            count, end = count + 1, span.end_frame
    return count


def select_priorities(report: FeedbackReport) -> None:
    """The coach summary decides when present; otherwise rank repeated, independent evidence."""
    if report.summary is not None:
        report.priority_ids = [p.finding_id for p in report.summary.priorities]
        report.strength_ids = list(report.summary.strength_ids)
        return
    knowledge = entries()
    spans = {e.id: e for e in report.evidence}
    groups = {}
    for finding in report.findings:
        groups.setdefault((finding.knowledge_id, finding.kind), []).append(finding)
    priorities, strengths = [], []
    for (key, _kind), findings in groups.items():
        # Do not combine strengths and faults into one alleged repeated issue.
        turns = _independent(
            {r.segment_id: spans[r.segment_id] for f in findings for r in f.references}.values()
        )
        supported = [f for f in findings if f.assessment == "Supported"]
        representative = (supported or findings)[0]
        if representative.kind == "strength":
            strengths.append((not bool(supported), -turns, representative.id))
        elif turns >= 3:
            priorities.append(
                (not bool(supported), -turns, knowledge[key]["priority"], representative.id)
            )
    report.priority_ids = [item[-1] for item in sorted(priorities)[:3]]
    report.strength_ids = [item[-1] for item in sorted(strengths)[:3]]
