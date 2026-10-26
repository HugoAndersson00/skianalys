"""Validate citations and observability; choose priorities from repeated evidence.

These checks constrain a model's output. They do not verify the truth of visual
observations; independent coach evaluation remains a release requirement.
"""

from __future__ import annotations

import hashlib
import re

from skianalys.core.feedback.knowledge import entries
from skianalys.core.feedback.models import FeedbackFinding, FeedbackReport, VisualBatch

UNMEASURED = re.compile(
    r"\d|\b(?:pressure|forces?|newtons?|degrees?|injur\w*|weakness|strength|fatigue|"
    r"valgus|varus|acl|diagnos\w*)\b|\bthree.dimensional\b|true .*angle"
    r"|(?:centre|center) of mass|edge angle|weight distribution|energy loss|speed loss",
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
        if entry is None or report.context.discipline not in entry["disciplines"]:
            reason = "Unknown or inapplicable coaching topic"
        elif UNMEASURED.search(observation):
            reason = "Unsupported measurement or physical diagnosis"
        elif not all(s is not None and s.id in segment_ids for s in spans):
            reason = "Missing video evidence"
        elif len({r.segment_id for r in refs}) != len(refs):
            reason = "Duplicate sequence references"
        # Mixed views support general coordination, not view-specific alignment.
        elif visual.view not in entry["views"] and not (
            visual.view == "mixed"
            and report.context.view == "mixed"
            and visual.knowledge_id not in ("lateral_alignment", "fore_aft", "asymmetry")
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
            report.context.view == "mixed"
            or visual.limitations
            or any(s.quality.assessment != "Supported" for s in spans)
        ):
            assessment = "Tentative"
        if re.search(r"\b(?:inside|outside) (?:leg|knee|hip|ankle)\b", visual.observation, re.I):
            assessment = "Tentative"
            limitations.append(
                "Inside/outside leg roles are visually inferred, not verified labels."
            )
        if any(s.boundary == "window" for s in spans):
            assessment = "Tentative"
        signature = f"{visual.knowledge_id}:{visual.pattern}:" + ":".join(
            f"{r.segment_id},{r.frames}" for r in refs
        )
        accepted.append(
            FeedbackFinding(
                id=hashlib.sha256(signature.encode()).hexdigest()[:16],
                knowledge_id=visual.knowledge_id,
                pattern=visual.pattern,
                kind="strength" if visual.pattern == "coordinated" else "improvement",
                title=entry["title"],
                observation=observation,
                explanation=entry["explanation"]
                + " "
                + entry.get("discipline_notes", {}).get(report.context.discipline, ""),
                cue=entry.get("pattern_cues", {}).get(visual.pattern, entry["cue"]),
                drill=entry["drill"],
                assessment=assessment,
                limitations=limitations,
                references=refs,
                source_ids=entry["sources"],
            )
        )
    return accepted, rejected


def select_priorities(report: FeedbackReport) -> None:
    """Only distinct complete turns count toward recurrence; overlapping windows do not."""
    knowledge = entries()
    spans = {e.id: e for e in report.evidence}
    groups = {}
    for finding in report.findings:
        groups.setdefault((finding.knowledge_id, finding.pattern), []).append(finding)
    priorities, strengths = [], []
    for (key, _pattern), findings in groups.items():
        # Do not combine contrary patterns into one alleged repeated issue.
        turn_ids = {
            r.segment_id
            for f in findings
            for r in f.references
            if spans[r.segment_id].boundary != "window"
        }
        supported = [f for f in findings if f.assessment == "Supported"]
        representative = (supported or findings)[0]
        if representative.kind == "strength":
            strengths.append((not bool(supported), -len(turn_ids), representative.id))
        elif len(turn_ids) >= 3:
            priorities.append(
                (not bool(supported), -len(turn_ids), knowledge[key]["priority"], representative.id)
            )
    report.priority_ids = [item[-1] for item in sorted(priorities)[:3]]
    report.strength_ids = [item[-1] for item in sorted(strengths)[:3]]
