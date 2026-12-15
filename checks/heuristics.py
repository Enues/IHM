"""Deterministic Nielsen usability heuristic rules."""

from __future__ import annotations

from state import UIElement, UsabilityIssue

GENERIC_PLACEHOLDERS: set[str] = {
    "enter here",
    "type here",
    "choose",
    "select",
    "input",
    "text",
    "enter",
}

REQUIRED_MARKERS: tuple[str, ...] = ("*", "required", "mandatory", "optional")

FEEDBACK_OR_PROGRESS_KEYWORDS: tuple[str, ...] = (
    "step ",
    " of ",
    "progress",
    "error",
    "invalid",
    "valid",
    "success",
    "saved",
    "submitted",
    "confirm",
    "please enter",
    "help:",
    "note:",
    "tip:",
)


def _union_bboxes(bboxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    return (x1, y1, x2 - x1, y2 - y1)


def check_required_field_indicators(elements: list[UIElement]) -> list[UsabilityIssue]:
    """Flag multi-field forms that lack any '*' or 'required'/'optional' markers."""
    inputs = [e for e in elements if e.type in ("input", "select")]
    if len(inputs) < 2:
        return []

    labels = [e for e in elements if e.type == "label"]
    non_header_text = [e for e in elements if e.type in ("label", "text")]

    has_marker = any(
        any(marker in e.text.lower() for marker in REQUIRED_MARKERS)
        for e in non_header_text
    )
    if has_marker:
        return []

    label_names = [e.text for e in labels if e.text.strip()] or [e.id for e in inputs]
    affected = labels + inputs
    return [
        UsabilityIssue(
            id="RAW-HEUR-REQ-01",
            category="missing_required_indicator",
            claim="Form fields do not indicate which inputs are required or optional.",
            evidence=(
                f"Detected {len(inputs)} form inputs with labels {label_names}, but 0 visible '*' "
                "or 'required'/'optional' markers were found anywhere in the form."
            ),
            evidence_metrics={
                "input_count": len(inputs),
                "label_count": len(labels),
                "required_markers_found": 0,
            },
            severity="High",
            recommendation=(
                "Add visible required-field indicators (e.g., '*' with a short legend '* Required field') "
                "and pair them with HTML `required` and `aria-required='true'` attributes."
            ),
            confidence=0.88,
            verification_status="heuristic_rule_match",
            bbox=_union_bboxes([e.bbox for e in affected]),
            element_ids=[e.id for e in affected],
            source_agent="heuristic",
        )
    ]


def check_ambiguous_labels_and_placeholders(elements: list[UIElement]) -> list[UsabilityIssue]:
    """Flag generic non-descriptive placeholders (e.g., 'Enter here', 'Choose') or overly terse labels."""
    generic_inputs: list[UIElement] = []
    for el in elements:
        if el.type not in ("input", "select"):
            continue
        cleaned = el.text.strip().lower()
        if cleaned in GENERIC_PLACEHOLDERS:
            generic_inputs.append(el)

    if not generic_inputs:
        return []

    desc = ", ".join(
        f"{el.metadata.get('label_text', el.id)} ('{el.text}')" for el in generic_inputs
    )
    return [
        UsabilityIssue(
            id="RAW-HEUR-LBL-01",
            category="ambiguous_label",
            claim="Form inputs use generic, non-descriptive placeholder text.",
            evidence=(
                f"Detected {len(generic_inputs)} input(s) with generic placeholder copy: {desc}."
            ),
            evidence_metrics={
                "generic_placeholder_count": len(generic_inputs),
                "placeholders": [el.text for el in generic_inputs],
            },
            severity="Low",
            recommendation=(
                "Replace generic placeholders like 'Enter here' or 'Choose' with concrete format examples "
                "(e.g., 'Jane Doe', 'jane.doe@university.edu', 'Select a degree program')."
            ),
            confidence=0.84,
            verification_status="heuristic_rule_match",
            bbox=_union_bboxes([e.bbox for e in generic_inputs]),
            element_ids=[e.id for e in generic_inputs],
            source_agent="heuristic",
        )
    ]


def check_progress_and_feedback_indicators(elements: list[UIElement]) -> list[UsabilityIssue]:
    """Flag multi-field forms lacking visible progress, help, or validation/confirmation cues."""
    inputs = [e for e in elements if e.type in ("input", "select")]
    buttons = [e for e in elements if e.type == "button"]
    if len(inputs) < 3 or not buttons:
        return []

    all_non_header = [e for e in elements if e.type not in ("header", "link")]
    combined_text = " ".join(e.text.lower() for e in all_non_header if e.text)

    has_feedback_or_progress = any(
        kw in combined_text for kw in FEEDBACK_OR_PROGRESS_KEYWORDS
    )
    if has_feedback_or_progress:
        return []

    submit_candidates = [
        b
        for b in buttons
        if any(k in b.text.lower() for k in ("submit", "save", "register", "pay", "continue", "send"))
    ]
    focus_elements = submit_candidates or buttons
    return [
        UsabilityIssue(
            id="RAW-HEUR-FB-01",
            category="missing_feedback",
            claim="Possible issue: Unclear form feedback with no visible progress, helper, or validation state.",
            evidence=(
                f"Form contains {len(inputs)} input fields and {len(buttons)} action button(s), "
                "but no visible progress indicator, field-level help text, or validation/confirmation region "
                "was detected in the screenshot."
            ),
            evidence_metrics={
                "input_count": len(inputs),
                "button_count": len(buttons),
                "feedback_cues_detected": 0,
            },
            severity="High",
            recommendation=(
                "Provide clear inline validation messages (using aria-live='polite' or role='alert'), "
                "helper text for expected formats, and an explicit confirmation or progress state after submission."
            ),
            confidence=0.68,
            verification_status="possible_issue_needs_human_review",
            is_possible_issue=True,
            limitation_note=(
                "Screenshot-only analysis cannot verify whether inline validation errors or confirmation "
                "messages appear dynamically after clicking Submit; run with a live local URL or review manually."
            ),
            bbox=_union_bboxes([e.bbox for e in focus_elements]),
            element_ids=[e.id for e in focus_elements],
            source_agent="heuristic",
        )
    ]


def check_heuristics(elements: list[UIElement]) -> list[UsabilityIssue]:
    """Run all deterministic Nielsen usability heuristic checks."""
    issues: list[UsabilityIssue] = []
    issues.extend(check_required_field_indicators(elements))
    issues.extend(check_ambiguous_labels_and_placeholders(elements))
    issues.extend(check_progress_and_feedback_indicators(elements))
    return issues
