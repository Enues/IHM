"""Structured report renderers: JSON (source of truth), Markdown, and self-contained HTML."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape

from reports.annotator import annotate_screenshot
from state import EvaluatorState, UsabilityReport

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Usability Evaluation Report - {{ report.run_id }}</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      margin: 0;
      padding: 32px;
      line-height: 1.5;
    }
    .container { max-width: 1120px; margin: 0 auto; }
    header {
      background: #1e293b;
      color: #ffffff;
      padding: 24px 28px;
      border-radius: 10px;
      margin-bottom: 24px;
    }
    header h1 { margin: 0 0 8px 0; font-size: 24px; }
    .meta { font-size: 13px; color: #cbd5e1; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }
    .kpi {
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 16px;
      text-align: center;
    }
    .kpi .num { font-size: 28px; font-weight: 700; }
    .kpi .lbl { font-size: 12px; color: #475569; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi.high .num { color: #d93025; }
    .kpi.med .num { color: #e37400; }
    .kpi.low .num { color: #1a73e8; }
    .panel {
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 20px 24px;
      margin-bottom: 24px;
    }
    .annotated-img {
      width: 100%;
      height: auto;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }
    .issue-card {
      border: 1px solid #e2e8f0;
      border-left: 5px solid #1a73e8;
      border-radius: 8px;
      padding: 16px 20px;
      margin-bottom: 16px;
      background: #ffffff;
    }
    .issue-card.High { border-left-color: #d93025; }
    .issue-card.Medium { border-left-color: #e37400; }
    .issue-card.Low { border-left-color: #1a73e8; }
    .issue-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }
    .badge {
      display: inline-block;
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
    }
    .sev-High { background: #fde8e8; color: #b91c1c; }
    .sev-Medium { background: #fef3c7; color: #b45309; }
    .sev-Low { background: #dbeafe; color: #1d4ed8; }
    .ver-badge { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
    .ver-dom { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .ver-possible { background: #fff7ed; color: #9a3412; border: 1px solid #fdba74; }
    .field-row { margin: 6px 0; font-size: 14px; }
    .field-row strong { color: #1e293b; }
    .limitation-box {
      margin-top: 10px;
      padding: 10px 14px;
      background: #fffbeb;
      border: 1px solid #fcd34d;
      border-radius: 6px;
      font-size: 13px;
      color: #92400e;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Automatic Usability Evaluation Report</h1>
      <div class="meta">
        Run ID: <strong>{{ report.run_id }}</strong> |
        Generated: {{ report.generated_at }} |
        Input Image: {{ report.input_image_path }}
        {% if report.input_url %} | Tested URL: {{ report.input_url }}{% endif %}
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi"><div class="num">{{ report.summary.get('total', 0) }}</div><div class="lbl">Total Issues</div></div>
      <div class="kpi high"><div class="num">{{ report.summary.get('High', 0) }}</div><div class="lbl">High Severity</div></div>
      <div class="kpi med"><div class="num">{{ report.summary.get('Medium', 0) }}</div><div class="lbl">Medium Severity</div></div>
      <div class="kpi low"><div class="num">{{ report.summary.get('Low', 0) }}</div><div class="lbl">Low Severity</div></div>
      <div class="kpi"><div class="num">{{ report.summary.get('dom_verified', 0) }}</div><div class="lbl">DOM Verified</div></div>
      <div class="kpi"><div class="num">{{ report.summary.get('possible_issues', 0) }}</div><div class="lbl">Possible Issues</div></div>
    </section>

    {% if image_src %}
    <section class="panel">
      <h2>Annotated Evidence Screenshot</h2>
      <img class="annotated-img" src="{{ image_src }}" alt="Annotated usability evidence screenshot" />
    </section>
    {% endif %}

    <section class="panel">
      <h2>Validated Usability Findings ({{ report.issues | length }})</h2>
      {% if not report.issues %}
        <p>No usability issues were detected above configured thresholds.</p>
      {% endif %}
      {% for issue in report.issues %}
      <article class="issue-card {{ issue.severity }}">
        <div class="issue-header">
          <strong>{{ issue.id }}</strong>
          <span class="badge sev-{{ issue.severity }}">{{ issue.severity }}</span>
          <span class="badge ver-badge">{{ issue.category }}</span>
          <span class="badge {% if issue.verification_status == 'verified_by_dom' %}ver-dom{% elif issue.is_possible_issue %}ver-possible{% else %}ver-badge{% endif %}">
            {{ issue.verification_status }} (conf: {{ "%.2f"|format(issue.confidence) }})
          </span>
        </div>
        <div class="field-row"><strong>Claim:</strong> {{ issue.claim }}</div>
        <div class="field-row"><strong>Measured Evidence:</strong> {{ issue.evidence }}</div>
        <div class="field-row"><strong>Recommendation:</strong> {{ issue.recommendation }}</div>
        <div class="field-row">
          <strong>Source Agent(s):</strong> {{ issue.source_agent }}
          {% if issue.bbox %} | <strong>BBox:</strong> {{ issue.bbox }}{% endif %}
        </div>
        {% if issue.is_possible_issue and issue.limitation_note %}
        <div class="limitation-box">
          <strong>Epistemic Humility / Limitation:</strong> {{ issue.limitation_note }}
        </div>
        {% endif %}
      </article>
      {% endfor %}
    </section>

    {% if report.browser_evidence %}
    <section class="panel">
      <h2>Browser DOM &amp; Interaction Evidence</h2>
      <div class="field-row"><strong>Allowed:</strong> {{ report.browser_evidence.get('allowed') }}</div>
      {% if report.browser_evidence.get('error') %}
      <div class="field-row"><strong>Note:</strong> {{ report.browser_evidence.get('error') }}</div>
      {% else %}
      <div class="field-row">
        <strong>Fields Inspected:</strong> {{ (report.browser_evidence.get('fields') or []) | length }} |
        <strong>Buttons Inspected:</strong> {{ (report.browser_evidence.get('buttons') or []) | length }} |
        <strong>Empty Submit Feedback Detected:</strong> {{ (report.browser_evidence.get('empty_submit_test') or {}).get('feedback_detected') }}
      </div>
      {% endif %}
    </section>
    {% endif %}
  </div>
</body>
</html>
"""


def build_report_model(
    state: EvaluatorState,
    annotated_image_path: str | None = None,
) -> UsabilityReport:
    """Build the canonical UsabilityReport Pydantic object from EvaluatorState."""
    issues = list(state.get("validated_findings", []))
    summary = {
        "total": len(issues),
        "High": sum(1 for i in issues if i.severity == "High"),
        "Medium": sum(1 for i in issues if i.severity == "Medium"),
        "Low": sum(1 for i in issues if i.severity == "Low"),
        "possible_issues": sum(1 for i in issues if i.is_possible_issue),
        "dom_verified": sum(1 for i in issues if i.verification_status == "verified_by_dom"),
    }
    return UsabilityReport(
        run_id=state["run_id"],
        input_image_path=state["input_image_path"],
        input_url=state.get("input_url"),
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary=summary,
        browser_evidence=state.get("browser_evidence"),
        issues=issues,
        annotated_image_path=annotated_image_path or state.get("annotated_image_path"),
    )


def render_json_report(report: UsabilityReport, output_path: str) -> str:
    """Write canonical JSON report (source of truth)."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return str(dst)


def render_markdown_report(report: UsabilityReport, output_path: str) -> str:
    """Render structured Markdown usability report from UsabilityReport."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        f"# Usability Evaluation Report (`{report.run_id}`)",
        "",
        f"- **Input Screenshot:** `{report.input_image_path}`",
        f"- **Tested URL:** `{report.input_url}`" if report.input_url else "- **Tested URL:** None (screenshot-only mode)",
        f"- **Generated At (UTC):** `{report.generated_at}`",
    ]
    if report.annotated_image_path:
        lines.append(f"- **Annotated Screenshot:** `{report.annotated_image_path}`")

    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Total | High | Medium | Low | DOM Verified | Possible Issues |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| {report.summary.get('total', 0)} | {report.summary.get('High', 0)} | "
            f"{report.summary.get('Medium', 0)} | {report.summary.get('Low', 0)} | "
            f"{report.summary.get('dom_verified', 0)} | {report.summary.get('possible_issues', 0)} |",
            "",
            "## Validated Usability Findings",
            "",
        ]
    )

    if not report.issues:
        lines.append("No usability issues were detected above configured thresholds.")
    else:
        for issue in report.issues:
            lines.extend(
                [
                    f"### {issue.id} [{issue.severity}] — {issue.claim}",
                    f"- **Category:** `{issue.category}`",
                    f"- **Measured Evidence:** {issue.evidence}",
                    f"- **Recommendation:** {issue.recommendation}",
                    f"- **Confidence / Verification:** `{issue.confidence:.2f}` (`{issue.verification_status}`)",
                    f"- **Source Agent(s):** `{issue.source_agent}`",
                ]
            )
            if issue.bbox:
                lines.append(f"- **Bounding Box:** `{list(issue.bbox)}`")
            if issue.is_possible_issue and issue.limitation_note:
                lines.append(f"> **Limitation / Epistemic Note:** {issue.limitation_note}")
            lines.append("")

    dst.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return str(dst)


def render_html_report(
    report: UsabilityReport,
    output_path: str,
    embed_image: bool = True,
) -> str:
    """Render standalone styled HTML usability report using Jinja2 with autoescaping."""
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    image_src: str | None = None
    if report.annotated_image_path:
        ann_path = Path(report.annotated_image_path)
        if ann_path.exists():
            if embed_image:
                b64 = base64.b64encode(ann_path.read_bytes()).decode("ascii")
                image_src = f"data:image/png;base64,{b64}"
            else:
                image_src = ann_path.name

    env = Environment(autoescape=select_autoescape(["html", "xml"]))
    template = env.from_string(HTML_TEMPLATE)
    html_str = template.render(report=report, image_src=image_src)
    dst.write_text(html_str, encoding="utf-8")
    return str(dst)


def render_reports(state: EvaluatorState, output_dir: str) -> dict[str, Any]:
    """Generate annotated screenshot + JSON, Markdown, and HTML reports into output_dir."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = state["run_id"]

    annotated_path = annotate_screenshot(
        image_path=state["input_image_path"],
        issues=state.get("validated_findings", []),
        output_path=str(out_root / f"annotated_{run_id}.png"),
    )

    report = build_report_model(state, annotated_image_path=annotated_path)
    json_path = render_json_report(report, str(out_root / f"report_{run_id}.json"))
    md_path = render_markdown_report(report, str(out_root / f"report_{run_id}.md"))
    html_path = render_html_report(report, str(out_root / f"report_{run_id}.html"), embed_image=True)

    return {
        "annotated_image_path": annotated_path,
        "report_paths": {
            "json": json_path,
            "md": md_path,
            "html": html_path,
        },
    }
