"""Interaction Simulation Agent: live Playwright DOM & empty-submit task verification."""

from __future__ import annotations

from typing import Any

from browser.runner import inspect_page_and_simulate
from checks.style_consistency import color_distance_rgb
from state import EvaluatorState, UsabilityIssue


def _union_bboxes(bboxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int] | None:
    valid = [b for b in bboxes if b and len(b) == 4 and b[2] > 0 and b[3] > 0]
    if not valid:
        return None
    x1 = min(b[0] for b in valid)
    y1 = min(b[1] for b in valid)
    x2 = max(b[0] + b[2] for b in valid)
    y2 = max(b[1] + b[3] for b in valid)
    return (max(0, x1), max(0, y1), max(1, x2 - x1), max(1, y2 - y1))


def _is_neutral(rgb: tuple[int, int, int]) -> bool:
    return (max(rgb) - min(rgb)) <= 24


def simulate_interaction(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: inspect live DOM and simulate empty submission when input_url is set."""
    input_url = (state.get("input_url") or "").strip()
    if not input_url:
        return {"browser_evidence": None}

    evidence = inspect_page_and_simulate(input_url)
    if not evidence.get("allowed") or evidence.get("error"):
        return {"browser_evidence": evidence}

    existing = list(state.get("raw_findings", []))
    dom_issues: list[UsabilityIssue] = []
    idx = 1

    fields: list[dict[str, Any]] = evidence.get("fields", [])
    buttons: list[dict[str, Any]] = evidence.get("buttons", [])
    submit_test: dict[str, Any] = evidence.get("empty_submit_test", {})

    # 1. DOM check for missing required / aria-required indicators (U-01)
    if len(fields) >= 2:
        req_count = sum(
            1
            for f in fields
            if f.get("required")
            or f.get("aria_required")
            or "*" in (f.get("label_text") or "")
            or "required" in (f.get("label_text") or "").lower()
        )
        if req_count == 0:
            field_names = [f.get("label_text") or f.get("name") or f.get("id") for f in fields]
            dom_issues.append(
                UsabilityIssue(
                    id=f"RAW-DOM-{idx:02d}",
                    category="missing_required_indicator",
                    claim="Form fields omit both visual required indicators and semantic required/aria-required DOM attributes.",
                    evidence=(
                        f"Playwright DOM inspection found {len(fields)} visible form fields {field_names}: "
                        "0 have HTML `required`, 0 have `aria-required='true'`, and 0 labels include '*' or 'required'."
                    ),
                    evidence_metrics={
                        "dom_field_count": len(fields),
                        "dom_required_count": 0,
                    },
                    severity="High",
                    recommendation=(
                        "Add visible '*' required indicators (with a clear legend) and set HTML `required` "
                        "and `aria-required='true'` on mandatory fields."
                    ),
                    confidence=0.98,
                    verification_status="verified_by_dom",
                    bbox=_union_bboxes([tuple(f["bbox"]) for f in fields if f.get("bbox")]),
                    source_agent="interaction",
                )
            )
            idx += 1

    # 2. DOM check for computed CSS button style inconsistency (U-02)
    if len(buttons) >= 2:
        radii = [float(b.get("border_radius_px", 0.0)) for b in buttons]
        radius_diff = max(radii) - min(radii)
        max_color_diff = 0.0
        for i in range(len(buttons)):
            for j in range(i + 1, len(buttons)):
                c1 = buttons[i].get("bg_rgb")
                c2 = buttons[j].get("bg_rgb")
                if c1 and c2 and not _is_neutral(tuple(c1)) and not _is_neutral(tuple(c2)):
                    max_color_diff = max(max_color_diff, color_distance_rgb(tuple(c1), tuple(c2)))
        if radius_diff >= 6.0 or max_color_diff >= 60.0:
            desc = "; ".join(
                f"'{b.get('text')}' (border-radius={b.get('border_radius')}, bg={b.get('background_color')})"
                for b in buttons
            )
            dom_issues.append(
                UsabilityIssue(
                    id=f"RAW-DOM-{idx:02d}",
                    category="button_inconsistency",
                    claim="Computed CSS confirms inconsistent action button shapes and colors.",
                    evidence=(
                        f"Playwright computed styles across {len(buttons)} buttons [{desc}]: "
                        f"border-radius delta={radius_diff:.1f}px, competing color distance={max_color_diff:.1f}."
                    ),
                    evidence_metrics={
                        "dom_radius_diff_px": round(radius_diff, 1),
                        "dom_color_diff_rgb": round(max_color_diff, 1),
                    },
                    severity="Medium",
                    recommendation=(
                        "Unify button CSS border-radius and height tokens, and style the secondary Cancel action "
                        "with a neutral/outlined variant rather than a competing saturated pill."
                    ),
                    confidence=0.97,
                    verification_status="verified_by_dom",
                    bbox=_union_bboxes([tuple(b["bbox"]) for b in buttons if b.get("bbox")]),
                    source_agent="interaction",
                )
            )
            idx += 1

    # 3. DOM check for computed placeholder contrast (U-03)
    low_ph_fields = [
        f
        for f in fields
        if f.get("placeholder_contrast_ratio") is not None
        and float(f["placeholder_contrast_ratio"]) < 4.5
    ]
    if low_ph_fields:
        ratios = [float(f["placeholder_contrast_ratio"]) for f in low_ph_fields]
        desc = ", ".join(
            f"{f.get('label_text') or f.get('name')} ('{f.get('placeholder')}': "
            f"{f['placeholder_contrast_ratio']:.2f}:1, color={f.get('placeholder_color')} on {f.get('computed_bg_color')})"
            for f in low_ph_fields
        )
        dom_issues.append(
            UsabilityIssue(
                id=f"RAW-DOM-{idx:02d}",
                category="low_contrast",
                claim="Computed CSS confirms weak placeholder text contrast below WCAG 4.5:1.",
                evidence=(
                    f"Playwright computed `::placeholder` styles for {len(low_ph_fields)} input(s): "
                    f"{desc} (min contrast {min(ratios):.2f}:1 < 4.5:1)."
                ),
                evidence_metrics={
                    "dom_min_placeholder_contrast": min(ratios),
                    "affected_fields": len(low_ph_fields),
                },
                severity="Medium",
                recommendation=(
                    "Update `input::placeholder` CSS color to #595959 or darker against #ffffff so contrast is >= 4.5:1."
                ),
                confidence=0.98,
                verification_status="verified_by_dom",
                bbox=_union_bboxes([tuple(f["bbox"]) for f in low_ph_fields if f.get("bbox")]),
                source_agent="interaction",
            )
        )
        idx += 1

    # 4. DOM check for silent empty-form submission / missing feedback (U-04)
    if submit_test.get("clicked_button_text") and not submit_test.get("feedback_detected"):
        submit_btn_bboxes = [
            tuple(b["bbox"])
            for b in buttons
            if b.get("type") == "submit" or "submit" in (b.get("text") or "").lower()
        ]
        dom_issues.append(
            UsabilityIssue(
                id=f"RAW-DOM-{idx:02d}",
                category="missing_feedback",
                claim="Submitting an empty form produces no validation error, alert, or confirmation feedback.",
                evidence=(
                    f"Playwright clicked '{submit_test['clicked_button_text']}' with all fields empty: "
                    f"native :invalid count={submit_test['native_invalid_count']}, "
                    f"aria-invalid count={submit_test['aria_invalid_count']}, "
                    f"alert/status messages added={len(submit_test['feedback_messages'])}, "
                    f"DOM text changed={submit_test['dom_text_changed']}."
                ),
                evidence_metrics={
                    "native_invalid_count": submit_test["native_invalid_count"],
                    "aria_invalid_count": submit_test["aria_invalid_count"],
                    "feedback_detected": False,
                },
                severity="High",
                recommendation=(
                    "Implement client/server form validation on submit: set aria-invalid='true' on missing "
                    "fields, render descriptive inline error messages inside an aria-live='polite' or role='alert' "
                    "container, and display a confirmation state on success."
                ),
                confidence=0.99,
                verification_status="verified_by_dom",
                bbox=_union_bboxes(submit_btn_bboxes or [tuple(b["bbox"]) for b in buttons if b.get("bbox")]),
                source_agent="interaction",
            )
        )
        idx += 1

    return {
        "browser_evidence": evidence,
        "raw_findings": [*existing, *dom_issues],
    }
