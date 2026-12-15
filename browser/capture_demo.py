"""Deterministic Playwright screenshot capture helper for local HTML demo pages."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from playwright.sync_api import sync_playwright


def capture_html_screenshot(
    html_path: str | Path,
    output_png_path: str | Path,
    width: int = 1280,
    height: int = 800,
) -> Path:
    """Render a local HTML demo page headlessly in Chromium and save a deterministic PNG."""
    html_file = Path(html_path).resolve()
    if not html_file.exists():
        raise FileNotFoundError(f"Demo HTML file not found: {html_file}")

    out_file = Path(output_png_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=1,
            )
            page = context.new_page()
            page.goto(html_file.as_uri(), wait_until="load")
            page.wait_for_timeout(150)
            page.screenshot(path=str(out_file), full_page=False)
        finally:
            browser.close()

    return out_file


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Capture screenshot of a local HTML demo page.")
    parser.add_argument("--html", required=True, help="Path to local HTML file.")
    parser.add_argument("--output", required=True, help="Output PNG path.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    args = parser.parse_args(argv)
    out = capture_html_screenshot(args.html, args.output, args.width, args.height)
    print(f"Saved screenshot to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
