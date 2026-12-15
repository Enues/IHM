"""Pillow visual evidence annotator: draws severity-colored bounding boxes and issue ID badges."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from state import Severity, UsabilityIssue

SEVERITY_COLORS: dict[Severity, tuple[int, int, int]] = {
    "High": (217, 48, 37),      # Red
    "Medium": (227, 116, 0),    # Amber / Orange
    "Low": (26, 115, 232),      # Blue
}


def _load_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def annotate_screenshot(
    image_path: str,
    issues: list[UsabilityIssue],
    output_path: str,
) -> str:
    """Draw bounding boxes and non-overlapping issue ID badges onto a copy of the screenshot."""
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"Screenshot to annotate not found: {src}")

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    base = Image.open(src).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    img_w, img_h = base.size

    font = _load_font(size=14)
    placed_badges: list[tuple[int, int, int, int]] = []
    page_level_notes: list[str] = []

    for issue in issues:
        color = SEVERITY_COLORS.get(issue.severity, (26, 115, 232))
        suffix = "?" if issue.is_possible_issue else ""
        badge_text = f"{issue.id} ({issue.severity[0]}{suffix})"

        if issue.bbox is None:
            page_level_notes.append(badge_text)
            continue

        x, y, w, h = issue.bbox
        x1 = max(0, min(img_w - 1, x))
        y1 = max(0, min(img_h - 1, y))
        x2 = max(x1 + 1, min(img_w - 1, x + w))
        y2 = max(y1 + 1, min(img_h - 1, y + h))

        # Translucent highlight fill + crisp border
        draw_overlay.rectangle(
            [x1, y1, x2, y2],
            fill=(*color, 28),
            outline=(*color, 235),
            width=3,
        )

        # Compute badge dimensions and avoid colliding with previously placed badges
        tb = draw_overlay.textbbox((0, 0), badge_text, font=font)
        tw = (tb[2] - tb[0]) + 12
        th = (tb[3] - tb[1]) + 8

        bx = max(4, min(img_w - tw - 4, x1))
        by = y1 - th - 2 if y1 - th - 2 >= 4 else y1 + 4

        attempts = 0
        while any(_rects_overlap((bx, by, bx + tw, by + th), prev) for prev in placed_badges) and attempts < 12:
            if bx + tw + 6 < img_w - tw:
                bx += tw + 6
            else:
                bx = max(4, min(img_w - tw - 4, x1))
                by = min(img_h - th - 4, by + th + 4)
            attempts += 1

        badge_rect = (bx, by, bx + tw, by + th)
        placed_badges.append(badge_rect)

        draw_overlay.rectangle(badge_rect, fill=(*color, 240))
        draw_overlay.text((bx + 6, by + 3), badge_text, fill=(255, 255, 255, 255), font=font)

    if page_level_notes:
        note_str = "Page-level issues: " + ", ".join(page_level_notes)
        tb = draw_overlay.textbbox((0, 0), note_str, font=font)
        tw = (tb[2] - tb[0]) + 16
        th = (tb[3] - tb[1]) + 10
        draw_overlay.rectangle((8, img_h - th - 8, 8 + tw, img_h - 8), fill=(30, 41, 59, 230))
        draw_overlay.text((16, img_h - th - 4), note_str, fill=(255, 255, 255, 255), font=font)

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    combined.save(dst, format="PNG")
    return str(dst)
