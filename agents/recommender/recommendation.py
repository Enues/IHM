"""Recommendation Agent: actionable fix enrichment and standardized severity assignment."""

from __future__ import annotations

from typing import Any

from state import EvaluatorState, Severity, UsabilityIssue

CATEGORY_RECOMMENDATIONS: dict[str, str] = {
    "missing_required_indicator": (
        "Add visible '*' required-field indicators with a concise legend ('* Required field') "
        "and pair them with HTML `required` and `aria-required='true'` attributes on mandatory inputs."
    ),
    "button_inconsistency": (
        "Standardize sibling action buttons to share a consistent border-radius, height, and label casing; "
        "use one high-contrast solid primary button and a visually subordinate neutral or outlined secondary button."
    ),
    "low_contrast": (
        "Adjust foreground and background color tokens to achieve at least 4.5:1 WCAG AA contrast "
        "for normal text/placeholders (e.g., #595959 or darker on #ffffff) and 3.0:1 for large headings."
    ),
    "missing_feedback": (
        "Implement inline validation and submission status feedback using an `aria-live='polite'` or "
        "`role='alert'` container, set `aria-invalid='true'` on invalid fields, and display clear progress/confirmation states."
    ),
    "target_size": (
        "Increase interactive control dimensions to at least 44x44px via CSS `min-width`/`min-height` "
        "and adequate hit-area padding to prevent mis-taps and pointer errors."
    ),
    "alignment_spacing": (
        "Align stacked form fields to a shared vertical grid column and enforce uniform spacing "
        "(e.g., CSS flex/grid column with consistent gap) to strengthen visual grouping."
    ),
    "ambiguous_label": (
        "Provide persistent descriptive `<label for='...'>` elements and replace generic placeholders "
        "('Enter here', 'Choose') with concrete input format examples."
    ),
    "missing_progress_or_help": (
        "Add a visible step/progress indicator and brief format helper text near complex inputs."
    ),
    "navigation_clarity": (
        "Ensure navigation links use clear, consistent labels, active-state styling, and adequate hit areas."
    ),
}

DEFAULT_SEVERITY_BY_CATEGORY: dict[str, Severity] = {
    "missing_required_indicator": "High",
    "missing_feedback": "High",
    "button_inconsistency": "Medium",
    "low_contrast": "Medium",
    "target_size": "Medium",
    "alignment_spacing": "Low",
    "ambiguous_label": "Low",
    "missing_progress_or_help": "Low",
    "navigation_clarity": "Low",
}


def _normalize_severity(issue: UsabilityIssue) -> Severity:
    """Enforce standardized High/Medium/Low rubric while preserving severe measured failures."""
    if issue.category in ("missing_required_indicator", "missing_feedback"):
        return "High"
    if issue.category == "target_size":
        w = issue.evidence_metrics.get("width_px", 44)
        h = issue.evidence_metrics.get("height_px", 44)
        if min(int(w), int(h)) < 28:
            return "High"
        return "Medium"
    if issue.category == "low_contrast":
        ratio = issue.evidence_metrics.get("contrast_ratio")
        if isinstance(ratio, (int, float)) and ratio < 2.0 and not issue.is_possible_issue:
            return "High"
        return "Medium"
    if issue.category == "alignment_spacing":
        max_dev = issue.evidence_metrics.get("max_deviation_px", 0)
        if isinstance(max_dev, (int, float)) and max_dev >= 20:
            return "Medium"
        return "Low"
    if issue.category == "ambiguous_label":
        if issue.evidence_metrics.get("unlabeled_input_count", 0) > 0:
            return "High"
        return "Low"
    return DEFAULT_SEVERITY_BY_CATEGORY.get(issue.category, issue.severity)


def enrich_recommendations(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: enrich each finding with concrete remediation guidance and normalized severity."""
    raw_findings = state.get("raw_findings", [])
    enriched: list[UsabilityIssue] = []

    for issue in raw_findings:
        playbook_fix = CATEGORY_RECOMMENDATIONS.get(issue.category, "")
        existing_rec = issue.recommendation.strip()
        if len(existing_rec) < 45 and playbook_fix:
            recommendation = f"{existing_rec.rstrip('. ')}. {playbook_fix}"
        elif not existing_rec and playbook_fix:
            recommendation = playbook_fix
        else:
            recommendation = existing_rec

        normalized_sev = _normalize_severity(issue)
        enriched.append(
            issue.model_copy(
                update={
                    "severity": normalized_sev,
                    "recommendation": recommendation,
                }
            )
        )

    return {"raw_findings": enriched}
