"""Deterministic visual style consistency checks for sibling action buttons."""

from __future__ import annotations

import math

from state import UIElement, UsabilityIssue


def color_distance_rgb(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
) -> float:
    """Euclidean distance between two RGB tuples."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def _is_neutral_color(rgb: tuple[int, int, int]) -> bool:
    """Return True if an RGB color is low-saturation neutral gray/white/black."""
    return (max(rgb) - min(rgb)) <= 24


def _union_bboxes(bboxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    return (x1, y1, x2 - x1, y2 - y1)


def check_button_style_consistency(
    elements: list[UIElement],
    radius_diff_threshold: float = 6.0,
    color_diff_threshold: float = 60.0,
) -> list[UsabilityIssue]:
    """Detect inconsistent button shapes (border radius), colors, heights, or casing among sibling buttons."""
    buttons = [e for e in elements if e.type == "button"]
    if len(buttons) < 2:
        return []

    radii = [b.border_radius_estimate for b in buttons]
    radius_diff = max(radii) - min(radii)

    heights = [b.bbox[3] for b in buttons]
    height_diff = max(heights) - min(heights)

    # Check competing saturated fill colors (e.g., bright blue primary + bright teal secondary)
    max_competing_color_diff = 0.0
    for i in range(len(buttons)):
        for j in range(i + 1, len(buttons)):
            c1 = buttons[i].dominant_colors[0] if buttons[i].dominant_colors else None
            c2 = buttons[j].dominant_colors[0] if buttons[j].dominant_colors else None
            if c1 is not None and c2 is not None:
                if not _is_neutral_color(c1) and not _is_neutral_color(c2):
                    dist = color_distance_rgb(c1, c2)
                    max_competing_color_diff = max(max_competing_color_diff, dist)

    # Check uppercase vs mixed-case mismatch among multi-letter button labels
    labeled = [b for b in buttons if len(b.text.strip()) >= 3]
    has_upper = any(b.text.strip().isupper() for b in labeled)
    has_mixed = any(not b.text.strip().isupper() for b in labeled)
    casing_mismatch = has_upper and has_mixed

    reasons: list[str] = []
    if radius_diff >= radius_diff_threshold:
        reasons.append(f"border-radius differs by {radius_diff:.1f}px (radii={[round(r, 1) for r in radii]})")
    if max_competing_color_diff >= color_diff_threshold:
        reasons.append(
            f"competing saturated button fill colors differ by RGB distance {max_competing_color_diff:.1f}"
        )
    if height_diff > 8:
        reasons.append(f"button heights differ by {height_diff}px (heights={heights})")
    if casing_mismatch and (radius_diff >= radius_diff_threshold or max_competing_color_diff >= color_diff_threshold):
        reasons.append("text casing is mixed (ALL CAPS vs Title Case)")

    if not reasons:
        return []

    btn_summary = "; ".join(
        f"'{b.text or b.id}' (bbox={list(b.bbox)}, radius={b.border_radius_estimate:.1f}px, "
        f"fill=rgb{b.dominant_colors[0] if b.dominant_colors else ()})"
        for b in buttons
    )

    return [
        UsabilityIssue(
            id="RAW-STYLE-01",
            category="button_inconsistency",
            claim="Action buttons have inconsistent visual styling (shape, color, or hierarchy).",
            evidence=(
                f"Compared {len(buttons)} action buttons [{btn_summary}]: " + "; ".join(reasons) + "."
            ),
            evidence_metrics={
                "button_count": len(buttons),
                "radius_diff_px": round(radius_diff, 2),
                "max_competing_color_diff_rgb": round(max_competing_color_diff, 1),
                "height_diff_px": height_diff,
                "casing_mismatch": casing_mismatch,
            },
            severity="Medium",
            recommendation=(
                "Standardize sibling action buttons to share a consistent border-radius, height, and casing, "
                "using one solid primary button and a visually subordinate neutral/outlined secondary button."
            ),
            confidence=0.90,
            verification_status="measured_from_pixels",
            bbox=_union_bboxes([b.bbox for b in buttons]),
            element_ids=[b.id for b in buttons],
            source_agent="layout",
        )
    ]
