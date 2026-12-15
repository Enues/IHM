"""Deterministic WCAG 2.1 pixel-sampling contrast checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from state import UIElement, UsabilityIssue


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Compute WCAG 2.1 relative luminance for an sRGB 8-bit color tuple."""
    channels = []
    for channel in rgb:
        c = max(0.0, min(1.0, float(channel) / 255.0))
        if c <= 0.03928:
            channels.append(c / 12.92)
        else:
            channels.append(((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def compute_contrast_ratio(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
) -> float:
    """Compute WCAG 2.1 contrast ratio in [1.0, 21.0]."""
    l1 = relative_luminance(fg_rgb)
    l2 = relative_luminance(bg_rgb)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return float((lighter + 0.05) / (darker + 0.05))


def _union_bboxes(bboxes: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    return (x1, y1, x2 - x1, y2 - y1)


def estimate_region_contrast(
    image_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    inset: int = 0,
) -> dict[str, Any]:
    """Estimate foreground/background RGB and WCAG contrast ratio from pixels inside bbox."""
    img_h, img_w = image_rgb.shape[:2]
    x, y, w, h = bbox
    x1 = max(0, x + inset)
    y1 = max(0, y + inset)
    x2 = min(img_w, x + w - inset)
    y2 = min(img_h, y + h - inset)

    if x2 <= x1 or y2 <= y1:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img_w, x + w), min(img_h, y + h)

    patch = image_rgb[y1:y2, x1:x2]
    if patch.size == 0:
        return {
            "bg_rgb": (255, 255, 255),
            "fg_rgb": (255, 255, 255),
            "contrast_ratio": 1.0,
            "fg_pixel_ratio": 0.0,
            "uncertain": True,
        }

    pixels = patch.reshape(-1, 3).astype(np.float32)

    # Estimate dominant background color via 16-level bin mode
    quant = (pixels // 16).astype(np.int32)
    keys = quant[:, 0] * 256 + quant[:, 1] * 16 + quant[:, 2]
    unique_keys, counts = np.unique(keys, return_counts=True)
    bg_key = unique_keys[int(np.argmax(counts))]
    bg_pixels = pixels[keys == bg_key]
    bg_rgb_arr = np.round(np.median(bg_pixels, axis=0)).astype(int)
    bg_rgb = (int(bg_rgb_arr[0]), int(bg_rgb_arr[1]), int(bg_rgb_arr[2]))

    # Foreground pixels: sufficiently distant from background
    dists = np.linalg.norm(pixels - np.asarray(bg_rgb, dtype=np.float32), axis=1)
    fg_mask = dists >= 15.0
    fg_pixels = pixels[fg_mask]
    fg_dists = dists[fg_mask]
    fg_ratio = float(len(fg_pixels) / max(1, len(pixels)))

    if len(fg_pixels) < 6:
        return {
            "bg_rgb": bg_rgb,
            "fg_rgb": bg_rgb,
            "contrast_ratio": 1.0,
            "fg_pixel_ratio": round(fg_ratio, 4),
            "uncertain": True,
        }

    # Select core stroke pixels (top 25% most distant from background) to counter anti-aliasing
    cutoff = float(np.percentile(fg_dists, 75))
    core_fg = fg_pixels[fg_dists >= cutoff]
    if len(core_fg) == 0:
        core_fg = fg_pixels
    fg_rgb_arr = np.round(np.median(core_fg, axis=0)).astype(int)
    fg_rgb = (int(fg_rgb_arr[0]), int(fg_rgb_arr[1]), int(fg_rgb_arr[2]))

    ratio = compute_contrast_ratio(fg_rgb, bg_rgb)
    # Mark uncertain when stroke area is tiny or anti-aliasing variance is notable
    uncertain = fg_ratio < 0.025 or len(core_fg) < 20
    return {
        "bg_rgb": bg_rgb,
        "fg_rgb": fg_rgb,
        "contrast_ratio": round(ratio, 2),
        "fg_pixel_ratio": round(fg_ratio, 4),
        "uncertain": uncertain,
    }


def check_contrast(
    image_rgb: np.ndarray,
    elements: list[UIElement],
    normal_threshold: float = 4.5,
    large_threshold: float = 3.0,
) -> list[UsabilityIssue]:
    """Evaluate foreground/background contrast for text, labels, buttons, and input placeholders."""
    issues: list[UsabilityIssue] = []
    placeholder_failures: list[tuple[UIElement, dict[str, Any]]] = []
    counter = 1

    for el in elements:
        if el.type not in ("input", "select", "button", "label", "link", "text"):
            continue
        if not el.text.strip():
            continue

        inset = 6 if el.type in ("input", "select") else (4 if el.type == "button" else 0)
        stats = estimate_region_contrast(image_rgb, el.bbox, inset=inset)
        ratio = float(stats["contrast_ratio"])

        # Skip regions with no detectable foreground strokes (e.g., blank input)
        if stats["fg_pixel_ratio"] == 0.0:
            continue

        is_large_text = el.type == "text" and el.bbox[3] >= 26
        threshold = large_threshold if is_large_text else normal_threshold
        if ratio >= threshold:
            continue

        if el.type in ("input", "select") and el.metadata.get("is_placeholder_like"):
            placeholder_failures.append((el, stats))
            continue

        severity = "High" if ratio < 2.2 and el.type in ("button", "label") else "Medium"
        uncertain = bool(stats["uncertain"])
        status = (
            "possible_issue_needs_human_review"
            if uncertain
            else "measured_from_pixels"
        )
        limitation = (
            "Pixel-sampled contrast on anti-aliased screenshot text can vary slightly from "
            "computed CSS color values; confirm exact foreground/background tokens via DOM or manual review."
            if uncertain
            else None
        )
        issues.append(
            UsabilityIssue(
                id=f"RAW-CONTRAST-{counter:02d}",
                category="low_contrast",
                claim=(
                    f"Possible issue: Low text contrast on {el.type} '{el.text}'."
                    if uncertain
                    else f"Low foreground/background contrast on {el.type} '{el.text}'."
                ),
                evidence=(
                    f"Element {el.id} ({el.type} '{el.text}') at bbox {list(el.bbox)} measured "
                    f"contrast ratio {ratio:.2f}:1 (fg rgb{stats['fg_rgb']} on bg rgb{stats['bg_rgb']}), "
                    f"below WCAG AA threshold {threshold:.1f}:1."
                ),
                evidence_metrics={
                    "contrast_ratio": ratio,
                    "wcag_threshold": threshold,
                    "fg_rgb": list(stats["fg_rgb"]),
                    "bg_rgb": list(stats["bg_rgb"]),
                },
                severity=severity,
                recommendation=(
                    f"Darken the foreground text or lighten the background on '{el.text}' "
                    f"to achieve at least {threshold:.1f}:1 WCAG AA contrast (e.g., #595959 or darker on white)."
                ),
                confidence=0.72 if uncertain else 0.88,
                verification_status=status,
                is_possible_issue=uncertain,
                limitation_note=limitation,
                bbox=el.bbox,
                element_ids=[el.id],
                source_agent="accessibility",
            )
        )
        counter += 1

    if placeholder_failures:
        ratios = [float(s["contrast_ratio"]) for _, s in placeholder_failures]
        min_ratio = min(ratios)
        max_ratio = max(ratios)
        bboxes = [el.bbox for el, _ in placeholder_failures]
        el_ids = [el.id for el, _ in placeholder_failures]
        field_desc = ", ".join(
            f"{el.metadata.get('label_text', el.id)} ('{el.text}': {s['contrast_ratio']:.2f}:1)"
            for el, s in placeholder_failures
        )
        issues.append(
            UsabilityIssue(
                id=f"RAW-CONTRAST-{counter:02d}",
                category="low_contrast",
                claim="Possible issue: Weak placeholder text contrast inside form inputs.",
                evidence=(
                    f"Sampled {len(placeholder_failures)} input placeholder(s) below WCAG 4.5:1: "
                    f"{field_desc} (range {min_ratio:.2f}:1–{max_ratio:.2f}:1)."
                ),
                evidence_metrics={
                    "min_contrast_ratio": min_ratio,
                    "max_contrast_ratio": max_ratio,
                    "wcag_threshold": normal_threshold,
                    "affected_fields": len(placeholder_failures),
                },
                severity="Medium",
                recommendation=(
                    "Increase placeholder text contrast to at least 4.5:1 against the input background "
                    "(e.g., use #595959 or #4b5563 on #ffffff) so hint text remains legible."
                ),
                confidence=0.75,
                verification_status="possible_issue_needs_human_review",
                is_possible_issue=True,
                limitation_note=(
                    "Pixel-sampled contrast on anti-aliased screenshot placeholder text may vary slightly "
                    "from computed CSS color tokens; verify via DOM inspection or manual review."
                ),
                bbox=_union_bboxes(bboxes),
                element_ids=el_ids,
                source_agent="accessibility",
            )
        )

    return issues
