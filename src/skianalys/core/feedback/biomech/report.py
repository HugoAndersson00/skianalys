"""The measured coaching report: ranked faults and strengths in words, without AI.

The AI report (core.feedback.coach) has the same shape, so the panel shows either.
"""

from __future__ import annotations

from skianalys.core.feedback.biomech.clip import BiomechRun
from skianalys.core.feedback.biomech.features import BY_ID
from skianalys.core.feedback.biomech.rules import Evidence, Signal, assess, elements, rank
from skianalys.core.feedback.models import (
    MAX_STRENGTHS,
    MAX_WORK_ON,
    Coaching,
    CoachItem,
    Measured,
)

SIDES = {"left-leaning turns", "right-leaning turns"}


def fmt(value: float, unit: str) -> str:
    if unit == "deg":
        return f"{value:.0f}°"
    if unit == "CV":
        return f"{100 * value:.0f}% turn-to-turn variation"
    if unit.startswith("%"):
        return f"{value:.0f} {unit}"
    if unit == "s":
        return f"{value:.2f} s"
    if unit == "deg/s":
        return f"{value:.0f}°/s"
    return f"{value:.2f} {unit}"


def measured(evidence: Evidence) -> Measured:
    return Measured(
        feature=evidence.feature,
        name=evidence.name,
        value=round(evidence.value, 3),
        unit=evidence.unit,
        scope=evidence.scope,
        count=evidence.count,
    )


def _describe(evidence: list[Evidence]) -> str:
    """One sentence per measurement; a left/right pair of the same one becomes one."""
    parts, paired = [], set()
    for i, e in enumerate(evidence):
        if i in paired:
            continue
        other = next(
            (
                j
                for j, o in enumerate(evidence)
                if j > i and o.feature == e.feature and {e.scope, o.scope} == SIDES
            ),
            None,
        )
        if other is not None:
            paired.add(other)
            o = evidence[other]
            parts.append(
                f"{e.name}: {fmt(e.value, e.unit)} in {e.scope} vs {fmt(o.value, o.unit)} "
                f"in {o.scope} ({e.count + o.count} turns)"
            )
        elif e.scope == "all turns" or e.scope == "turn spread":
            parts.append(f"{e.name}: {fmt(e.value, e.unit)} ({e.count} turns)")
        else:
            parts.append(f"{e.name}: {fmt(e.value, e.unit)} in {e.scope} ({e.count} turns)")
    return "; ".join(parts) + "."


def _item(signal: Signal, discipline: str, known: dict[str, dict]) -> CoachItem:
    element = known[signal.element]
    a = signal.assessment
    sided = {e.feature for e in signal.side_evidence}
    evidence = list(signal.side_evidence) + [
        e for e in a.evidence if e not in signal.side_evidence and e.feature not in sided
    ]
    observation = _describe(evidence[:4])
    note = element.get(discipline, "")
    if signal.kind == "fault":
        title = element["fault"]["name"] + (f" in {signal.side}" if signal.side else "")
        biomechanics = " ".join(
            filter(None, [element["fault"]["mechanism"], element["fault"]["effect"], note])
        )
        if signal.relative:
            # Not clearly a fault: the area with the most room, explained by its principle.
            title = element["title"]
            observation = "No clear fault, but the most room to improve. " + observation
            biomechanics = " ".join(filter(None, [element["principle"], note]))
        elif signal.side and not signal.side_fault:
            # Acceptable on both sides, but clearly weaker on one.
            title = f"{element['title']}: weaker in {signal.side}"
            biomechanics = " ".join(filter(None, [element["principle"], note]))
        if signal.side:
            biomechanics += " " + known["symmetry"]["principle"]
        if signal.causes:
            biomechanics += (
                " It may also drive: "
                + ", ".join(known[k]["fault"]["name"].lower() for k in signal.causes)
                + "."
            )
        if signal.caused_by:
            biomechanics += (
                " Possible root cause to check first: "
                + ", ".join(known[k]["fault"]["name"].lower() for k in signal.caused_by)
                + "."
            )
        cue, drill, progression = element["cue"], element["drill"], element["progression"]
        turns = a.flagged
    else:
        title = element["strength"]["name"]
        if signal.relative:
            observation = "Relatively the strongest measured area in this run. " + observation
        biomechanics = " ".join(filter(None, [element["strength"]["description"], note]))
        cue, drill, progression = element["cue"], "", ""
        turns = a.good
    return CoachItem(
        element=signal.element,
        kind=signal.kind,
        title=title,
        observation=observation,
        biomechanics=biomechanics,
        cue=cue,
        drill=drill,
        progression=progression,
        evidence=[measured(e) for e in evidence[:6]],
        turns=sorted(turns)[:12],
        confidence=a.confidence,
        relative=signal.relative,
        side=signal.side or "",
        sources=list(element["sources"]),
    )


def measured_report(run: BiomechRun, discipline: str) -> Coaching:
    """Coaching from the measurements and the knowledge base alone."""
    known = elements(discipline)
    if not run.turns:
        return Coaching(
            source="measured",
            summary="No complete turns could be measured in this selection. Track the "
            "skier, or mark edge changes, and choose a range with linked turns.",
            work_on=[],
            strengths=[],
        )
    faults, strengths = rank(assess(run, discipline), discipline)
    work_on = [_item(s, discipline, known) for s in faults[:MAX_WORK_ON]]
    keep = [_item(s, discipline, known) for s in strengths[:MAX_STRENGTHS]]
    views = {}
    for turn in run.turns:
        views[turn.view.view] = views.get(turn.view.view, 0) + 1
    seen = ", ".join(f"{n} {v}" for v, n in sorted(views.items(), key=lambda kv: -kv[1]))
    summary = f"Measured {len(run.turns)} turns ({seen} view). "
    if work_on:
        summary += "Work on first: " + work_on[0].title.lower()
        if len(work_on) > 1:
            summary += "; then " + "; ".join(i.title.lower() for i in work_on[1:])
        summary += ". "
    if keep:
        summary += "Keep: " + "; ".join(i.title.lower() for i in keep) + "."
    unmeasured = [
        e["title"].lower()
        for e in known.values()
        if not e["rules"] or all(not _measurable(run, r["feature"]) for r in e["rules"])
    ]
    if unmeasured:
        summary += (
            " Not measurable from the skeleton in this footage: " + ", ".join(unmeasured) + "."
        )
    return Coaching(
        source="measured",
        summary=summary,
        work_on=work_on,
        strengths=keep,
        next_run_focus=work_on[0].cue if work_on else "",
    )


def _measurable(run: BiomechRun, feature: str) -> bool:
    return feature in BY_ID and feature in run.summary
