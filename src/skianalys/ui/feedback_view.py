"""HTML presentation of the coaching reports and their measurements; all prose is escaped."""

from __future__ import annotations

from html import escape

import numpy as np

from skianalys.core.feedback.biomech.features import FEATURES
from skianalys.core.feedback.biomech.report import fmt
from skianalys.core.feedback.biomech.rules import knowledge
from skianalys.core.feedback.coach import athlete_side
from skianalys.core.feedback.knowledge import sources

FACING = {
    "toward_camera": "Filmed from the front: sides below are your own (mirrored from the screen).",
    "away_from_camera": "Filmed from behind: sides below are your own.",
    "changes": "The camera view changes: sides are given as seen on screen.",
    "unclear": "Facing unclear: sides are given as seen on screen.",
}


def _p(text: str) -> str:
    return f"<p>{escape(text)}</p>"


def _turn_links(report, numbers) -> str:
    rows = {t.number: t for t in report.turns}
    return " &middot; ".join(
        f'<a href="loop:{rows[n].start_frame}:{rows[n].end_frame}">Turn {n}</a>'
        for n in numbers
        if n in rows
    )


def _citations(keys) -> str:
    paper = sources()
    return " &middot; ".join(
        f'<a href="{escape(paper[k]["url"], quote=True)}">{escape(paper[k]["title"])}</a>'
        for k in keys
        if k in paper
    )


def item_html(report, item, number=None, facing="") -> str:
    tags = [f"{item.confidence} confidence"]
    if item.relative:
        tags.append("room to improve" if item.kind == "fault" else "relative strength")
    if item.side:
        tags.append(athlete_side(item.side, facing))
    if not item.evidence:
        tags.append("seen in the frames, not measured")
    heading = f"{number}. {escape(item.title)}" if number else escape(item.title)
    html = f"<h3>{heading}</h3><small>{escape(' · '.join(tags))}</small>"
    html += _p(item.observation)
    html += "<b>Biomechanics</b>" + _p(item.biomechanics)
    html += "<b>Focus</b>" + _p(item.cue)
    if item.drill:
        html += "<b>Drill</b>" + _p(item.drill)
    if item.progression:
        html += "<b>Progression</b>" + _p(item.progression)
    links = _turn_links(report, item.turns)
    if links:
        html += f"<p>Watch: {links}</p>"
    if item.sources:
        html += f"<p><small>Research: {_citations(item.sources)}</small></p>"
    return html


def overview_html(report, outdated=False, error="", busy=False, show_measured=False) -> str:
    banner = ""
    if error:
        banner = "<h3>AI coaching not produced</h3>" + _p(error)
        banner += '<p><a href="action:ai">Try again</a> · The measured review is shown below.</p>'
    if report is None:
        return banner + (
            "<h2>Review your skiing</h2><p>Choose GS or SL, then "
            '<a href="action:track">track the skier</a>. The app measures every turn and '
            "writes a measured review; AI coaching checks it on the video when you ask.</p>"
        )
    if outdated:
        banner += (
            "<p><b>Outdated report.</b> The selection, markers or tracking changed since this "
            'report was made. <a href="action:ai">Analyse again</a> to update it.</p>'
        )
    if busy:
        banner += "<p><b>The AI coach is reviewing your video.</b> This takes about a minute.</p>"
    ai = report.coaching if not show_measured else None
    coaching = ai or report.measured
    title = "AI coaching" if ai else "Measured review"
    html = banner + f"<h2>{title} · {report.context.discipline}</h2>"
    facing = coaching.facing
    if facing in FACING:
        html += f"<p><small>{escape(FACING[facing])}</small></p>"
    html += _p(coaching.summary)
    if coaching.next_run_focus:
        html += f"<p><b>Next run:</b> {escape(coaching.next_run_focus)}</p>"
    if coaching.work_on:
        html += "<h2>Work on</h2>" + "".join(
            item_html(report, item, n, facing) for n, item in enumerate(coaching.work_on, 1)
        )
    if coaching.strengths:
        html += "<h2>Strengths</h2>" + "".join(
            item_html(report, item, facing=facing) for item in coaching.strengths
        )
    if ai is None and report.turns and not busy:
        html += (
            '<p><a href="action:ai">Get AI coaching</a>: the AI checks these findings on key '
            "frames, adds what the skeleton can't see (skis, edging, poles, line) and maps "
            "screen sides to your own left and right.</p>"
        )
    elif ai is not None:
        html += '<p><a href="action:measured">Show the measured review</a></p>'
    html += (
        "<p><small>Measurements are 2D projections from the video; thresholds are coaching "
        "heuristics, not validated norms. Details shows every measurement.</small></p>"
    )
    return html


def _mean(values) -> float:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def details_html(report) -> str:
    if report is None:
        return "<p>Measurements appear after the skier is tracked.</p>"
    turns = report.turns
    views = {}
    for t in turns:
        views[t.view] = views.get(t.view, 0) + 1
    boundaries = (
        "marked edge changes" if report.boundaries == "markers" else "detected edge changes"
    )
    html = "<h2>Measurements</h2>" + _p(
        f"{len(turns)} turns from {boundaries}; views: "
        + (", ".join(f"{n} {v}" for v, n in views.items()) or "none")
        + ". Left/right are the way the skier leans on screen."
    )
    rows = ""
    for feature in FEATURES:
        values = [t.values.get(feature.id) for t in turns]
        mean = _mean(values)
        if not np.isfinite(mean):
            continue
        left = _mean(t.values.get(feature.id) for t in turns if t.side == "left")
        right = _mean(t.values.get(feature.id) for t in turns if t.side == "right")
        count = sum(v is not None for v in values)

        def cell(v, unit=feature.unit):
            return fmt(v, unit) if np.isfinite(v) else "–"

        rows += (
            f'<tr><td title="{escape(feature.definition, quote=True)}">{escape(feature.name)}</td>'
            f"<td>{cell(mean)}</td><td>{cell(left)}</td><td>{cell(right)}</td><td>{count}</td></tr>"
        )
    if rows:
        html += (
            '<table cellpadding="3"><tr><th align="left">Measurement</th><th>All</th>'
            "<th>Left-leaning</th><th>Right-leaning</th><th>Turns</th></tr>" + rows + "</table>"
        )
    html += (
        "<h3>Definitions</h3><ul>"
        + "".join(
            f"<li><b>{escape(f.name)}</b> ({escape(f.unit)}, {'/'.join(f.views)} view): "
            f"{escape(f.definition)}</li>"
            for f in FEATURES
        )
        + "</ul>"
    )
    if report.coaching is not None:
        html += "<h3>AI review of the measured findings</h3>"
        html += "<ul>" + "".join(f"<li>{escape(n)}</li>" for n in report.coaching.notes) + "</ul>"
        html += _p(
            f"Model: {report.model}. Tokens reported: {report.input_tokens} input, "
            f"{report.output_tokens} output."
        )
    return html


def research_html() -> str:
    data = knowledge()
    html = "<h2>Ski-racing biomechanics</h2>" + _p(data["notice"])
    for element in data["elements"]:
        html += f"<h3>{escape(element['title'])}</h3>" + _p(element["principle"])
        for discipline in ("GS", "SL"):
            if element.get(discipline):
                html += f"<b>{discipline}</b>" + _p(element[discipline])
        fault = element["fault"]
        html += f"<b>Fault: {escape(fault['name'])}</b>" + _p(
            fault["mechanism"] + " " + fault["effect"]
        )
        html += f"<b>Strength: {escape(element['strength']['name'])}</b>"
        html += _p(element["strength"]["description"])
        cited = _citations(element["sources"])
        html += (
            f"<p><small>{'Research: ' + cited if cited else 'Basis: coaching practice'}</small></p>"
        )
    html += "<h2>Research dossier</h2>"
    for source in sources().values():
        html += (
            f'<h3><a href="{escape(source["url"], quote=True)}">{escape(source["title"])}</a></h3>'
        )
        for name in ("population", "method", "finding", "limitations", "access"):
            html += f"<b>{name.title()}</b>" + _p(source[name])
    return html
