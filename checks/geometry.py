"""Deterministic geometry checks: interactive target size, alignment, spacing, and label proximity."""

from __future__ import annotations

import numpy as np

from state import UIElement, UsabilityIssue


def _union_bboxes(bboxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    return (x1, y1, x2 - x1, y2 - y1)


def check_target_sizes(
    elements: list[UIElement],
    min_width: int = 44,
    min_height: int = 44,
) -> list[UsabilityIssue]:
    """Check interactive controls against the 44x44 px minimum touch/click target size."""
    issues: list[UsabilityIssue] = []
    undersized: list[UIElement] = []

    for el in elements:
        if el.type not in ("button", "input", "select", "icon"):
            continue
        _, _, w, h = el.bbox
        if w < min_width or h < min_height:
            undersized.append(el)

    for idx, el in enumerate(undersized, start=1):
        _, _, w, h = el.bbox
        severe = w < 28 or h < 28
        label = el.text or el.id
        issues.append(
            UsabilityIssue(
                id=f"RAW-TARGET-{idx:02d}",
                category="target_size",
                claim=f"Interactive {el.type} '{label}' is smaller than the {min_width}x{min_height}px minimum target size.",
                evidence=(
                    f"Element {el.id} ({el.type} '{label}') measured {w}x{h}px at bbox {list(el.bbox)}, "
                    f"below the recommended {min_width}x{min_height}px touch/pointer target minimum."
                ),
                evidence_metrics={
                    "width_px": w,
                    "height_px": h,
                    "min_width_px": min_width,
                    "min_height_px": min_height,
                },
                severity="High" if severe else "Medium",
                recommendation=(
                    f"Increase the clickable area of '{label}' to at least {min_width}x{min_height}px "
                    "using CSS min-width/min-height and adequate padding."
                ),
                confidence=0.92,
                verification_status="measured_from_pixels",
                bbox=el.bbox,
                element_ids=[el.id],
                source_agent="accessibility",
            )
        )

    return issues


def check_alignment_and_spacing(
    elements: list[UIElement],
    align_tolerance_px: int = 8,
    spacing_cv_threshold: float = 0.35,
) -> list[UsabilityIssue]:
    """Check left-edge alignment and vertical spacing regularity of stacked form inputs."""
    issues: list[UsabilityIssue] = []
    inputs = sorted(
        [e for e in elements if e.type in ("input", "select")],
        key=lambda e: (e.bbox[1], e.bbox[0]),
    )
    if len(inputs) < 2:
        return issues

    # Check left-edge alignment against median x
    xs = [e.bbox[0] for e in inputs]
    median_x = float(np.median(xs))
    misaligned = [e for e in inputs if abs(e.bbox[0] - median_x) > align_tolerance_px]
    if misaligned:
        max_dev = max(abs(e.bbox[0] - median_x) for e in misaligned)
        details = ", ".join(
            f"{e.metadata.get('label_text', e.id)} (x={e.bbox[0]}px)" for e in inputs
        )
        issues.append(
            UsabilityIssue(
                id="RAW-ALIGN-01",
                category="alignment_spacing",
                claim="Form input fields are horizontally misaligned.",
                evidence=(
                    f"{len(misaligned)} of {len(inputs)} form inputs deviate from median left edge "
                    f"x={median_x:.1f}px by up to {max_dev:.1f}px (tolerance {align_tolerance_px}px): {details}."
                ),
                evidence_metrics={
                    "median_x_px": round(median_x, 1),
                    "max_deviation_px": round(max_dev, 1),
                    "tolerance_px": align_tolerance_px,
                },
                severity="Medium" if max_dev >= 20 else "Low",
                recommendation=(
                    "Align all stacked form inputs to a consistent left grid column using a shared "
                    "container layout (e.g., CSS flex/grid column with uniform padding)."
                ),
                confidence=0.90,
                verification_status="measured_from_pixels",
                bbox=_union_bboxes([e.bbox for e in inputs]),
                element_ids=[e.id for e in misaligned],
                source_agent="layout",
            )
        )

    # Check vertical spacing consistency between consecutive stacked fields
    if len(inputs) >= 3:
        gaps: list[float] = []
        for a, b in zip(inputs, inputs[1:]):
            gap = float(b.bbox[1] - (a.bbox[1] + a.bbox[3]))
            if gap > 0:
                gaps.append(gap)
        if len(gaps) >= 2:
            mean_gap = float(np.mean(gaps))
            std_gap = float(np.std(gaps))
            cv = std_gap / mean_gap if mean_gap > 0 else 0.0
            if cv > spacing_cv_threshold and (max(gaps) - min(gaps)) >= 14.0:
                issues.append(
                    UsabilityIssue(
                        id="RAW-SPACE-01",
                        category="alignment_spacing",
                        claim="Vertical spacing between stacked form fields is inconsistent.",
                        evidence=(
                            f"Measured vertical gaps between consecutive inputs: {[round(g, 1) for g in gaps]}px "
                            f"(mean={mean_gap:.1f}px, std={std_gap:.1f}px, CV={cv:.2f} > {spacing_cv_threshold})."
                        ),
                        evidence_metrics={
                            "gaps_px": [round(g, 1) for g in gaps],
                            "spacing_cv": round(cv, 3),
                        },
                        severity="Low",
                        recommendation=(
                            "Apply a uniform vertical rhythm (e.g., CSS gap: 20px) between all form field groups."
                        ),
                        confidence=0.86,
                        verification_status="measured_from_pixels",
                        bbox=_union_bboxes([e.bbox for e in inputs]),
                        element_ids=[e.id for e in inputs],
                        source_agent="layout",
                    )
                )

    return issues


def check_label_proximity(
    elements: list[UIElement],
    max_gap_px: int = 48,
) -> list[UsabilityIssue]:
    """Verify every form input has a nearby associated label."""
    issues: list[UsabilityIssue] = []
    el_by_id = {e.id: e for e in elements}
    inputs = [e for e in elements if e.type in ("input", "select")]

    orphan_inputs: list[UIElement] = []
    distant_pairs: list[tuple[UIElement, UIElement, int]] = []

    for inp in inputs:
        lbl_id = inp.metadata.get("associated_label_id")
        if not lbl_id or lbl_id not in el_by_id:
            orphan_inputs.append(inp)
            continue
        lbl = el_by_id[lbl_id]
        vert_gap = inp.bbox[1] - (lbl.bbox[1] + lbl.bbox[3])
        if vert_gap > max_gap_px:
            distant_pairs.append((lbl, inp, vert_gap))

    if orphan_inputs:
        issues.append(
            UsabilityIssue(
                id="RAW-LABEL-PROX-01",
                category="ambiguous_label",
                claim="One or more form inputs lack a clearly associated visible label.",
                evidence=(
                    f"{len(orphan_inputs)} input field(s) ({[e.id for e in orphan_inputs]}) had no "
                    "detected label within standard proximity."
                ),
                evidence_metrics={"unlabeled_input_count": len(orphan_inputs)},
                severity="High",
                recommendation=(
                    "Place a persistent, descriptive <label for='...'> element directly above or beside each input."
                ),
                confidence=0.82,
                verification_status="measured_from_pixels",
                bbox=_union_bboxes([e.bbox for e in orphan_inputs]),
                element_ids=[e.id for e in orphan_inputs],
                source_agent="layout",
            )
        )

    for idx, (lbl, inp, gap) in enumerate(distant_pairs, start=1):
        issues.append(
            UsabilityIssue(
                id=f"RAW-PROX-{idx:02d}",
                category="alignment_spacing",
                claim=f"Label '{lbl.text}' is visually too far from its associated input field.",
                evidence=(
                    f"Vertical gap between label {lbl.id} ('{lbl.text}') and input {inp.id} is {gap}px, "
                    f"exceeding the {max_gap_px}px proximity threshold."
                ),
                evidence_metrics={"label_gap_px": gap, "max_gap_px": max_gap_px},
                severity="Low",
                recommendation=(
                    f"Reduce vertical spacing between label '{lbl.text}' and its input to 6–12px to preserve Gestalt proximity."
                ),
                confidence=0.85,
                verification_status="measured_from_pixels",
                bbox=_union_bboxes([lbl.bbox, inp.bbox]),
                element_ids=[lbl.id, inp.id],
                source_agent="layout",
            )
        )

    return issues


def check_geometry(
    elements: list[UIElement],
    include_target_sizes: bool = False,
) -> list[UsabilityIssue]:
    """Run deterministic spatial layout checks (alignment, spacing, proximity, optional target sizes)."""
    issues: list[UsabilityIssue] = []
    issues.extend(check_alignment_and_spacing(elements))
    issues.extend(check_label_proximity(elements))
    if include_target_sizes:
        issues.extend(check_target_sizes(elements))
    return issues
