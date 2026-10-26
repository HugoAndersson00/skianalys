"""From measurements to ranked faults and strengths, using the biomechanics knowledge base.

Each element's rules score it 0..1 (1 = effective technique) from the measured turns:

turn         a feature per turn, between a "bad" and a "good" value (either direction)
range        a feature with a good band and bad values on both sides
variability  turn-to-turn spread of a feature (coefficient of variation)
symmetry     the difference between left- and right-leaning turns

An element's score is its weakest rule's. Low scores become faults, high ones strengths.
Faults whose likely cause is also a fault are marked as symptoms, and their causes
ranked up. There are always at least MIN_FAULTS faults and MIN_STRENGTHS strengths: when
the measurements show nothing clearly wrong (or right), the athlete's relatively weakest
(strongest) elements fill in, marked as relative.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files

import numpy as np

from skianalys.core.feedback.biomech.clip import BiomechRun
from skianalys.core.feedback.biomech.features import BY_ID

FAULT_BELOW = 0.45
STRENGTH_FROM = 0.75
FLAG_BELOW = 0.4  # a turn counts as showing the fault below this
MIN_FAULTS, MIN_STRENGTHS = 3, 2
MIN_TURNS = {"turn": 2, "range": 2, "variability": 4, "symmetry": 2}  # per side for symmetry
LOWER_IS_BETTER = {"apex_timing", "leg_length_ratio", "separation_index"}


@lru_cache(maxsize=1)
def knowledge() -> dict:
    raw = files("skianalys.core.feedback").joinpath("biomechanics.json").read_bytes()
    return json.loads(raw)


def elements(discipline: str | None = None) -> dict[str, dict]:
    return {
        e["id"]: e
        for e in knowledge()["elements"]
        if discipline is None or discipline in e.get("disciplines", ("GS", "SL"))
    }


@dataclass(frozen=True)
class Evidence:
    feature: str
    value: float
    scope: str  # "all turns", "left-leaning turns", "right-leaning turns", "turn spread"
    count: int  # turns behind the value

    @property
    def name(self) -> str:
        return BY_ID[self.feature].name

    @property
    def unit(self) -> str:
        return "CV" if self.scope == "turn spread" else BY_ID[self.feature].unit


@dataclass
class Assessment:
    element: str
    score: float  # 0..1, the weakest rule
    turns: int  # turns measured for the weakest rule
    evidence: list[Evidence]  # the weakest rule's measurements first
    flagged: list[int] = field(default_factory=list)  # turn numbers showing the fault
    good: list[int] = field(default_factory=list)  # turn numbers showing the strength
    confidence: str = "medium"


@dataclass
class Signal:
    element: str
    kind: str  # "fault" or "strength"
    relative: bool  # filled in as the athlete's weakest/strongest, not clearly so
    rank: float
    assessment: Assessment
    caused_by: list[str] = field(default_factory=list)  # other faults that may cause it
    causes: list[str] = field(default_factory=list)  # other faults it may cause
    # A side difference concerns another element (e.g. a hand dropping on one side):
    about: str | None = None
    side: str | None = None  # the weaker side: "left-leaning turns" / "right-leaning turns"
    side_evidence: list[Evidence] = field(default_factory=list)
    side_fault: bool = False  # the weaker side is itself in the fault range


def _band(value: float, good: float, bad: float) -> float:
    return float(np.clip((value - bad) / (good - bad), 0.0, 1.0))


def _range(value: float, rule: dict) -> float:
    if value < rule["low_good"]:
        return _band(value, rule["low_good"], rule["low_bad"])
    if value > rule["high_good"]:
        return _band(value, rule["high_good"], rule["high_bad"])
    return 1.0


def _rule(rule: dict, discipline: str) -> dict:
    return {**rule, **rule.get(discipline, {})}


def _values(run: BiomechRun, feature: str, side: str | None = None):
    pairs = [
        (m.number, m.values.get(feature, np.nan))
        for m in run.turns
        if side is None or m.side == side
    ]
    return [(n, v) for n, v in pairs if np.isfinite(v)]


def _score_rule(run: BiomechRun, rule: dict):
    """(score, turns, evidence, flagged, good) for one rule, or None without enough data."""
    kind, feature = rule["type"], rule["feature"]
    values = _values(run, feature)
    if kind in ("turn", "range"):
        if len(values) < MIN_TURNS[kind]:
            return None
        if kind == "turn":
            scores = [(n, _band(v, rule["good"], rule["bad"])) for n, v in values]
        else:
            scores = [(n, _range(v, rule)) for n, v in values]
        mean = float(np.mean([v for _, v in values]))
        return (
            float(np.mean([s for _, s in scores])),
            len(values),
            [Evidence(feature, mean, "all turns", len(values))],
            [n for n, s in scores if s < FLAG_BELOW],
            [n for n, s in scores if s >= STRENGTH_FROM],
        )
    if kind == "variability":
        if len(values) < MIN_TURNS[kind]:
            return None
        data = np.array([v for _, v in values])
        cv = float(data.std() / abs(data.mean())) if data.mean() else float("inf")
        return (
            _band(cv, rule["good"], rule["bad"]),
            len(values),
            [Evidence(feature, cv, "turn spread", len(values))],
            [],
            [],
        )
    left, right = _values(run, feature, "left"), _values(run, feature, "right")
    if min(len(left), len(right)) < MIN_TURNS["symmetry"]:
        return None
    lmean, rmean = np.mean([v for _, v in left]), np.mean([v for _, v in right])
    weaker = left if _side_is_weaker(feature, lmean, rmean) else right
    return (
        _band(abs(lmean - rmean), rule["good"], rule["bad"]),
        len(left) + len(right),
        [
            Evidence(feature, float(lmean), "left-leaning turns", len(left)),
            Evidence(feature, float(rmean), "right-leaning turns", len(right)),
        ],
        [n for n, _ in weaker],
        [],
    )


def _side_is_weaker(feature: str, left: float, right: float) -> bool:
    """Whether the left-leaning turns are the weaker side for this feature."""
    return left > right if feature in LOWER_IS_BETTER else left < right


def _owner(feature: str, known: dict[str, dict]) -> str | None:
    """The element whose per-turn rules use ``feature``."""
    for key, element in known.items():
        if key != "symmetry" and any(
            r["feature"] == feature and r["type"] in ("turn", "range") for r in element["rules"]
        ):
            return key
    return None


def _side_score(evidence: Evidence, element: dict, discipline: str) -> float:
    """The owner element's score for the weaker side's mean value."""
    for rule in element["rules"]:
        rule = _rule(rule, discipline)
        if rule["feature"] == evidence.feature:
            if rule["type"] == "turn":
                return _band(evidence.value, rule["good"], rule["bad"])
            if rule["type"] == "range":
                return _range(evidence.value, rule)
    return 1.0


def _quality(evidence: Evidence) -> float:
    """Higher is better, for picking the weaker side's evidence."""
    return -evidence.value if evidence.feature in LOWER_IS_BETTER else evidence.value


def assess(run: BiomechRun, discipline: str) -> dict[str, Assessment]:
    """A score per measurable element."""
    result = {}
    for element in elements(discipline).values():
        scored = [
            (s, r)
            for r in element["rules"]
            if (s := _score_rule(run, _rule(r, discipline))) is not None
        ]
        if not scored:
            continue
        scored.sort(key=lambda item: item[0][0])
        (score, turns, evidence, flagged, good), _ = scored[0]
        for (_, _, more, _, _), _ in scored[1:]:
            evidence = evidence + more
        views = [m.view.confident for m in run.turns]
        confidence = "high" if turns >= 6 else "medium" if turns >= 3 else "low"
        if views and sum(views) < len(views) / 2 and confidence != "low":
            confidence = {"high": "medium", "medium": "low"}[confidence]
        result[element["id"]] = Assessment(
            element["id"], score, turns, evidence, flagged, good, confidence
        )
    return result


def rank(assessments: dict[str, Assessment], discipline: str) -> tuple[list[Signal], list[Signal]]:
    """(faults, strengths), most important first, at least MIN_FAULTS and MIN_STRENGTHS
    when that many elements could be measured."""
    known = elements(discipline)
    coverage = {k: min(1.0, a.turns / 6) for k, a in assessments.items()}
    faults = {
        k: Signal(k, "fault", False, (1 - a.score) * known[k]["weight"] * coverage[k], a)
        for k, a in assessments.items()
        if a.score < FAULT_BELOW
    }
    symmetry = faults.pop("symmetry", None)
    if symmetry is not None:
        # Attribute the side difference to the element its measurement belongs to.
        lead = symmetry.assessment.evidence[:2]
        owner = _owner(lead[0].feature, known)
        side = min(lead, key=lambda e: _quality(e))
        symmetry.about, symmetry.side_evidence = owner, lead
        symmetry.side = side.scope
        side_fault = owner is not None and _side_score(side, known[owner], discipline) < FAULT_BELOW
        if owner in faults:
            target = faults[owner]
            target.about, target.side, target.side_evidence = owner, side.scope, lead
            target.side_fault = side_fault
            target.rank = max(target.rank, symmetry.rank)
        elif owner in assessments:
            # A real side difference: it replaces the element's own (relative) entry.
            target = Signal(owner, "fault", False, symmetry.rank, assessments[owner])
            target.about, target.side, target.side_evidence = owner, side.scope, lead
            target.side_fault = side_fault
            target.assessment.flagged = symmetry.assessment.flagged
            faults[owner] = target
        else:
            faults["symmetry"] = symmetry
    for key, signal in faults.items():
        signal.caused_by = [c for c in known[key]["caused_by"] if c in faults]
        for cause in signal.caused_by:
            faults[cause].causes.append(key)
    for signal in faults.values():
        # A root cause matters more than each of its symptoms.
        signal.rank += 0.5 * sum(faults[k].rank for k in signal.causes)
    ordered = sorted(faults.values(), key=lambda s: -s.rank)
    rest = sorted(
        (a for k, a in assessments.items() if k not in faults and k != "symmetry"),
        key=lambda a: a.score,
    )
    while len(ordered) < MIN_FAULTS and rest:
        a = rest.pop(0)
        ordered.append(Signal(a.element, "fault", True, 1 - a.score, a))
    used = {s.element for s in ordered} | {s.about for s in ordered}
    if symmetry is not None:
        used.add("symmetry")
    strong = sorted(
        (
            Signal(
                k,
                "strength",
                a.score < STRENGTH_FROM,
                a.score * known[k]["weight"] * coverage[k],
                a,
            )
            for k, a in assessments.items()
            if k not in used
        ),
        key=lambda s: (s.relative, -s.rank),
    )
    strengths = [s for s in strong if not s.relative]
    for signal in strong:
        if len(strengths) >= MIN_STRENGTHS:
            break
        if signal.relative:
            strengths.append(signal)
    return ordered, strengths
