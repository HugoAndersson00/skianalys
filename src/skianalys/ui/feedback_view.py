"""HTML presentation of local evidence and validated findings; all prose is escaped."""

from __future__ import annotations

from html import escape
from statistics import median

from skianalys.core.feedback.knowledge import catalogue, sources


def _paragraph(text):
    return f"<p>{escape(text)}</p>"


def reference_links(report, finding):
    spans = {s.id: s for s in report.evidence}
    links = []
    for ref in finding.references:
        segment = spans[ref.segment_id]
        for frame in ref.frames[:3]:
            stamp = (
                f"{segment.sample_times[frame]:.2f} s, " if frame in segment.sample_times else ""
            )
            links.append(
                f'<a href="seek:{frame}">{escape(segment.label)}, {stamp}frame {frame + 1}</a>'
            )
    return " &middot; ".join(links)


def _watch_links(report, finding):
    first = finding.references[0]
    segment = next(s for s in report.evidence if s.id == first.segment_id)
    return (
        f'<p><a href="loop:{segment.start_frame}:{segment.end_frame}">'
        f"Watch {segment.start_time:.1f}–{segment.end_time:.1f} s</a> &nbsp; "
        f'<a href="finding:{finding.id}">Explanation &amp; evidence</a></p>'
    )


def _label(finding):
    if finding.kind == "strength":
        return f"Strength · {finding.confidence} confidence"
    focus = "Possible focus" if finding.assessment == "Tentative" else "Focus"
    return f"{focus} · {finding.confidence} confidence"


def finding_html(report, finding, compact=False):
    paper = sources()
    citations = " &middot; ".join(
        f'<a href="{escape(paper[key]["url"], quote=True)}">{escape(paper[key]["title"])}</a>'
        for key in finding.source_ids
        if key in paper
    )
    limitations = "".join(f"<li>{escape(reason)}</li>" for reason in finding.limitations)
    # Reports from before the coach prompt have no model-written reason.
    why = finding.why_it_matters or finding.explanation
    if compact:
        return (
            f"<h3>{escape(finding.title)}</h3><small>{_label(finding)}</small>"
            + _paragraph(finding.observation)
            + "<b>Why it matters</b>"
            + _paragraph(why)
            + "<b>Try next run</b>"
            + _paragraph(finding.cue)
            + _watch_links(report, finding)
        )
    first = finding.references[0]
    segment = next(s for s in report.evidence if s.id == first.segment_id)
    return (
        f"<h3>{escape(finding.title)} &middot; {finding.assessment}</h3>"
        f"<small>{_label(finding)}</small>"
        + _paragraph(finding.observation)
        + "<b>Why it matters</b>"
        + _paragraph(why)
        + "<b>Try next run</b>"
        + _paragraph(finding.cue)
        + "<b>Drill</b>"
        + _paragraph(finding.drill)
        + f"<p>{reference_links(report, finding)} &middot; "
        f'<a href="loop:{segment.start_frame}:{segment.end_frame}">Replay sequence</a></p>'
        + (f"<ul>{limitations}</ul>" if limitations else "")
        + ("<b>Background</b>" + _paragraph(finding.explanation) if finding.why_it_matters else "")
        + "<p><small>"
        + (f"Research: {citations}" if citations else "Basis: coaching practice")
        + "</small></p>"
    )


def summary_html(report):
    """The coach's whole-run read, then priorities in the order to work on them."""
    summary = report.summary
    by_id = {f.id: f for f in report.findings}
    html = "<h3>Coach's summary</h3>" + _paragraph(summary.overall)
    if summary.priorities:
        html += "<h3>Work on first</h3>"
        for number, item in enumerate(summary.priorities, 1):
            finding = by_id[item.finding_id]
            html += (
                f"<h3>{number}. {escape(finding.title)}</h3><small>{_label(finding)}</small>"
                + _paragraph(finding.observation)
                + "<b>Why first</b>"
                + _paragraph(item.reason)
                + "<b>Focus next run</b>"
                + _paragraph(item.focus_cue)
                + "<b>Drill</b>"
                + _paragraph(finding.drill)
                + _watch_links(report, finding)
            )
    if summary.strength_ids:
        html += "<h3>Strengths to keep</h3>"
        for key in summary.strength_ids:
            finding = by_id[key]
            html += (
                f"<p><b>{escape(finding.title)}</b> &middot; "
                f"{escape(finding.observation)}</p>" + _watch_links(report, finding)
            )
    if summary.next_run_plan:
        html += (
            "<h3>Plan for your next run</h3><ol>"
            + "".join(f"<li>{escape(step)}</li>" for step in summary.next_run_plan)
            + "</ol>"
        )
    shown = {p.finding_id for p in summary.priorities} | set(summary.strength_ids)
    others = [f for f in report.findings if f.id not in shown]
    if others:
        html += "<h3>More observations</h3>"
        html += "".join(finding_html(report, f, compact=True) for f in others[:4])
    return html


def local_review_html(report):
    """A useful offline report, even when there are no AI coaching findings."""
    if not report.evidence:
        return (
            "<h2>Quick review</h2><p>No tracked video moments are available. "
            "Track the skier or select another part of the video.</p>"
        )
    spans = report.evidence
    usable = [s for s in spans if s.quality.assessment != "Not assessable"]
    turns = [s for s in usable if s.boundary != "window"]
    duration = max(s.end_time for s in spans) - min(s.start_time for s in spans)
    coverage = median(s.quality.raw_coverage for s in spans)
    html = f"<h2>Quick review · {report.context.discipline}</h2>"
    html += _paragraph(
        f"Reviewed {duration:.1f} seconds of video. "
        f"{len(usable)} of {len(spans)} sections have usable body tracking."
    )
    html += "<h3>What the video shows</h3>"
    if not usable:
        html += _paragraph(
            "The skier is not visible reliably enough for technique feedback "
            "in this selection. This is a filming or tracking limitation, "
            "not a judgement of the skiing."
        )
    elif coverage >= 0.8:
        html += _paragraph(
            f"The body is detected in about {coverage:.0%} of frames in a typical "
            "section, giving you useful moments to review below."
        )
    else:
        html += _paragraph(
            f"Typical body-tracking coverage is {coverage:.0%}. Occlusion, blur "
            "or a small skier image limits what can be concluded."
        )
    if turns:
        durations = [s.end_time - s.start_time for s in turns]
        noun = "marked" if all(s.boundary == "marker" for s in turns) else "estimated"
        html += _paragraph(
            f"{len(turns)} {noun} complete turns. Typical turn duration: "
            f"{median(durations):.2f} s, ranging from {min(durations):.2f} to "
            f"{max(durations):.2f} s. Different gates and terrain can explain timing changes."
        )
    else:
        html += _paragraph(
            "This selection is reviewed as short video sections because complete "
            "turn boundaries have not been confirmed. Individual movements can "
            "still be reviewed; turn timing needs edge-change markers."
        )
    for key, title in (
        ("inclination", "Projected body lean"),
        ("angulation", "Projected leg-to-trunk angulation"),
    ):
        values = [
            m.value
            for s in usable
            if s.quality.assessment == "Supported"
            for m in s.measurements
            if m.id == key
        ]
        if values:
            html += _paragraph(
                f"{title}: typical section peak {median(values):.0f}°. "
                "This is a 2D image measurement, not a target or a technique score."
            )
    if report.context.view == "mixed":
        html += _paragraph(
            "The view changes or is uncertain. This review covers visibility "
            "and timing; it cannot reliably grade lateral alignment or "
            "fore–aft balance. AI can add tentative visual observations."
        )
    html += "<h3>Moments to review</h3>"
    examples = sorted(spans, key=lambda s: s.quality.raw_coverage)[:3]
    for span in sorted(examples, key=lambda s: s.start_frame):
        label = (
            "Tracking is interrupted here"
            if span.quality.max_gap_seconds > 0.12
            else "Review the movement through this section"
        )
        html += (
            f'<p><a href="loop:{span.start_frame}:{span.end_frame}">'
            f"{span.start_time:.1f}–{span.end_time:.1f} s</a> · {label}</p>"
        )
    html += "<h3>Next step</h3>"
    if usable:
        html += (
            '<p><a href="action:ai">Get AI feedback</a> for visual coaching observations, '
            'or choose a clear short section under <a href="action:options">Options</a>. '
            "Mark edge changes with E for turn-by-turn timing.</p>"
        )
    else:
        html += (
            "<p>Try a closer, clearer section, or "
            '<a href="action:track">track the skier again</a>.</p>'
        )
    return html


def overview_html(report, outdated=False, error="", busy=False):
    banner = ""
    if error:
        banner = "<h3>AI report not produced</h3>" + _paragraph(error)
        banner += '<p><a href="action:ai">Try AI again</a> · Available results are kept below.</p>'
    if report is None:
        return banner + (
            "<h2>Review your skiing</h2><p>Choose GS or SL, then "
            '<a href="action:track">track the skier</a> to get a quick review. '
            "AI adds visual coaching suggestions when you are ready.</p>"
        )
    if outdated:
        banner += (
            "<p><b>Outdated report.</b> The selection or analysis settings changed. "
            "Rebuild the evidence and analyse again to update these observations.</p>"
        )
    if report.status == "local" and not report.findings:
        if busy:
            banner += (
                "<p><b>AI is reviewing your video.</b> Results will appear here as they arrive.</p>"
            )
        return banner + local_review_html(report)
    heading = "AI feedback so far" if report.status == "partial" else "AI feedback"
    html = banner + f"<h2>{heading} · {report.context.discipline}</h2>"
    if not report.findings and busy:
        return (
            html
            + "<p>Reviewing your video. Observations will appear here as they arrive.</p>"
            + local_review_html(report)
        )
    if not report.findings:
        html += "<h3>No reliable coaching observations yet</h3>"
        if report.rejected_findings:
            html += _paragraph(
                f"The AI returned {report.rejected_findings} observations, but "
                "their evidence did not match this video selection. They were "
                "left out rather than presented as coaching advice."
            )
        else:
            html += _paragraph(
                "The AI did not identify movements it could describe reliably "
                "from these frames. This does not mean the skiing is perfect "
                "or that the video has no useful information."
            )
        html += (
            "<p>Try a short, clear section, choose its view under Options, then "
            '<a href="action:ai">analyse again</a>. '
            "The quick review below is available offline.</p>"
        )
        return html + local_review_html(report)
    html += _paragraph(
        f"{len(report.findings)} observations linked to your video. "
        "These are coaching suggestions to review, not a technique score."
    )
    if report.summary is not None:
        return (
            html
            + summary_html(report)
            + "<p><small>All observations, measurements and sources are in Moments and Details. "
            "Independent coach validation is pending.</small></p>"
        )
    by_id = {f.id: f for f in report.findings}
    # Single observations are useful even without three independently established turns.
    improvements = [by_id[key] for key in report.priority_ids]
    improvements += [
        f for f in report.findings if f.kind == "improvement" and f.id not in report.priority_ids
    ]
    for kind, choices in (
        ("Things to work on", improvements),
        ("Strengths to keep", [f for f in report.findings if f.kind == "strength"]),
    ):
        selected, groups = [], set()
        for finding in choices:
            group = (finding.knowledge_id, finding.pattern, finding.title)
            if group not in groups:
                selected.append(finding)
                groups.add(group)
        if selected:
            html += f"<h3>{kind}</h3>"
            html += "".join(finding_html(report, finding, compact=True) for finding in selected[:3])
    html += (
        "<p><small>All observations, measurements and sources are in Moments and Details. "
        "Independent coach validation is pending.</small></p>"
    )
    return html


def evidence_html(report, selected=None):
    if not report:
        return "<p>Local evidence will appear after the skier is tracked.</p>"
    html = (
        "<h2>Evidence and limitations</h2><p>Angles are image projections. "
        "Engineering quality filters are not validated accuracy probabilities. "
        "Missing evidence is not a technical fault.</p>"
    )
    html += _paragraph(
        f"Model: {report.model}. AI requests completed: "
        f"{report.completed_batches}/{report.total_batches}. "
        f"Billed tokens reported: {report.input_tokens} input, {report.output_tokens} output."
    )
    if report.rejection_reasons:
        html += (
            "<h3>Why some AI observations were left out</h3><ul>"
            + "".join(
                f"<li>{escape(reason)}: {count}</li>"
                for reason, count in report.rejection_reasons.items()
            )
            + "</ul>"
        )
    evidence = [s for s in report.evidence if selected is None or s.id == selected]
    for span in evidence:
        html += (
            f"<h3>{escape(span.label)} &middot; {span.start_time:.2f}–{span.end_time:.2f} s</h3>"
        )
        boundary = {
            "marker": "Manually marked edge changes",
            "body_transition": "Estimated body transitions",
            "window": "Time window, not a complete turn",
        }[span.boundary]
        html += _paragraph(boundary + f". {span.quality.assessment}.")
        q = span.quality
        html += _paragraph(
            f"Raw body coverage {q.raw_coverage:.0%}; interpolated share "
            f"{q.interpolated_share:.0%}; geometry usable {q.geometry_coverage:.0%}; "
            f"longest raw gap {q.max_gap_seconds:.3f} s."
        )
        for measurement in span.measurements:
            html += _paragraph(
                f"{measurement.name}: {measurement.value:.2f} "
                f"{measurement.unit}. {measurement.definition}"
            )
        html += "<ul>" + "".join(f"<li>{escape(r)}</li>" for r in q.reasons) + "</ul>"
        html += (
            "<p>Original sampled frames: "
            + " &middot; ".join(
                f'<a href="seek:{frame}">{frame + 1}</a>' for frame in span.sample_frames
            )
            + f' &middot; <a href="loop:{span.start_frame}:{span.end_frame}">Replay</a></p>'
        )
        for finding in report.findings:
            if span.id in {r.segment_id for r in finding.references}:
                html += finding_html(report, finding)
    return html


def research_html():
    data = catalogue()
    html = "<h2>GS and SL research</h2>" + _paragraph(data["notice"])
    for entry in data["entries"]:
        html += f"<h3>{escape(entry['title'])}</h3>" + _paragraph(entry["explanation"])
        for discipline, note in entry.get("discipline_notes", {}).items():
            html += f"<b>{discipline}</b>" + _paragraph(note)
        html += "<b>Counterexamples and limits</b>" + _paragraph(entry["counterexamples"])
        if not entry["sources"]:
            html += _paragraph(
                "Basis: established coaching practice; no specific study is cited for this topic."
            )
    html += "<h2>Research dossier</h2>"
    for source in data["sources"]:
        html += (
            f'<h3><a href="{escape(source["url"], quote=True)}">{escape(source["title"])}</a></h3>'
        )
        for name in ("population", "method", "finding", "limitations", "access"):
            html += f"<b>{name.title()}</b>" + _paragraph(source[name])
    return html
