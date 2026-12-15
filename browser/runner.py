"""Safe Playwright browser runner and DOM evidence collector."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

from checks.contrast import compute_contrast_ratio

LOOPBACK_HOSTS: set[str] = {"localhost", "127.0.0.1", "::1"}


def _parse_css_rgb(css_color: Optional[str]) -> Optional[tuple[int, int, int]]:
    if not css_color:
        return None
    match = re.search(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", css_color)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _parse_px(css_val: Optional[str]) -> float:
    if not css_val:
        return 0.0
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*px", css_val)
    return float(match.group(1)) if match else 0.0


def normalize_url(url: str) -> str:
    """Convert a local filesystem HTML path to a file:// URI, or return URL trimmed."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    if not parsed.scheme:
        candidate = Path(raw).resolve()
        if candidate.exists():
            return candidate.as_uri()
    return raw


def is_url_allowed(
    url: str,
    extra_allowed_hosts: Optional[list[str]] = None,
) -> tuple[bool, str]:
    """Enforce responsible-use URL safety policy (local demo files, loopback, or allowlisted hosts)."""
    normalized = normalize_url(url)
    if not normalized:
        return False, "Empty URL provided."

    parsed = urlparse(normalized)
    scheme = parsed.scheme.lower()

    if scheme == "file":
        file_path = Path(unquote(parsed.path))
        if not file_path.exists():
            return False, f"Local file does not exist: {file_path}"
        if file_path.suffix.lower() not in {".html", ".htm"}:
            return False, f"Local file must be .html/.htm, got: {file_path.suffix}"
        return True, "Allowed local HTML demo file."

    if scheme in {"http", "https"}:
        host = (parsed.hostname or "").lower()
        allowed_hosts = set(LOOPBACK_HOSTS)
        if extra_allowed_hosts:
            allowed_hosts.update(h.strip().lower() for h in extra_allowed_hosts if h.strip())
        env_hosts = os.getenv("USABILITY_ALLOWED_HOSTS", "")
        if env_hosts:
            allowed_hosts.update(h.strip().lower() for h in env_hosts.split(",") if h.strip())
        if host in allowed_hosts:
            return True, f"Allowed host '{host}'."
        return (
            False,
            f"Host '{host}' is not permitted by default safety policy. Restrict Playwright to local "
            "demo pages (file://), localhost/127.0.0.1, or hosts listed in USABILITY_ALLOWED_HOSTS.",
        )

    return False, f"Unsupported or unsafe URL scheme: '{scheme}'."


def inspect_page_and_simulate(
    url: str,
    timeout_ms: int = 10000,
    extra_allowed_hosts: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Open a permitted page in headless Chromium, inspect DOM/CSS, and run empty-submit probe."""
    normalized = normalize_url(url)
    allowed, reason = is_url_allowed(normalized, extra_allowed_hosts=extra_allowed_hosts)
    if not allowed:
        return {
            "allowed": False,
            "url": url,
            "reason": reason,
            "error": reason,
        }

    console_errors: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                context = browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    device_scale_factor=1,
                )
                page = context.new_page()
                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text)
                    if msg.type == "error"
                    else None,
                )
                page.on("pageerror", lambda err: console_errors.append(str(err)))

                page.goto(normalized, wait_until="load", timeout=timeout_ms)
                page.wait_for_timeout(150)

                dom_snapshot: dict[str, Any] = page.evaluate(
                    """() => {
                    const rectObj = (el) => {
                        const r = el.getBoundingClientRect();
                        return [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)];
                    };
                    const isVisible = (el) => {
                        const r = el.getBoundingClientRect();
                        const st = window.getComputedStyle(el);
                        return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
                    };

                    const fields = [];
                    document.querySelectorAll('input, select, textarea').forEach((el) => {
                        if (!isVisible(el)) return;
                        if (el.tagName === 'INPUT' && ['submit', 'button', 'reset', 'hidden'].includes((el.type || '').toLowerCase())) {
                            return;
                        }
                        let labelText = '';
                        let hasLabel = false;
                        if (el.id) {
                            const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                            if (lbl) {
                                labelText = (lbl.innerText || '').trim();
                                hasLabel = true;
                            }
                        }
                        if (!hasLabel && el.closest('label')) {
                            labelText = (el.closest('label').innerText || '').trim();
                            hasLabel = true;
                        }
                        if (!hasLabel && el.getAttribute('aria-label')) {
                            labelText = el.getAttribute('aria-label').trim();
                            hasLabel = true;
                        }
                        const st = window.getComputedStyle(el);
                        const ph = window.getComputedStyle(el, '::placeholder');
                        fields.push({
                            id: el.id || '',
                            name: el.name || '',
                            tag: el.tagName.toLowerCase(),
                            type: (el.type || el.tagName.toLowerCase()).toLowerCase(),
                            placeholder: el.getAttribute('placeholder') || '',
                            required: Boolean(el.required || el.hasAttribute('required')),
                            aria_required: el.getAttribute('aria-required') === 'true',
                            has_associated_label: hasLabel,
                            label_text: labelText,
                            bbox: rectObj(el),
                            computed_bg_color: st.backgroundColor,
                            computed_color: st.color,
                            placeholder_color: ph ? ph.color : '',
                        });
                    });

                    const buttons = [];
                    document.querySelectorAll('button, input[type="submit"], input[type="button"], input[type="reset"]').forEach((el) => {
                        if (!isVisible(el)) return;
                        const st = window.getComputedStyle(el);
                        buttons.push({
                            text: (el.innerText || el.value || '').trim(),
                            type: (el.type || 'button').toLowerCase(),
                            bbox: rectObj(el),
                            border_radius: st.borderRadius,
                            background_color: st.backgroundColor,
                            color: st.color,
                        });
                    });

                    const navLinks = [];
                    document.querySelectorAll('a').forEach((el) => {
                        if (!isVisible(el)) return;
                        navLinks.push({
                            text: (el.innerText || '').trim(),
                            bbox: rectObj(el),
                        });
                    });

                    const bodyText = (document.body.innerText || '').trim();
                    const hasProgress = Boolean(
                        document.querySelector('progress, [role="progressbar"], .progress, .stepper')
                    ) || /step\\s+\\d+\\s+of\\s+\\d+/i.test(bodyText);

                    const feedbackSelector = '[role="alert"], [aria-live], .error, .invalid, .feedback, .success, .validation-message, .status-message';
                    const initialFeedbackNodes = Array.from(document.querySelectorAll(feedbackSelector))
                        .map((n) => (n.innerText || '').trim())
                        .filter((t) => t.length > 0);

                    return {
                        page_title: document.title || '',
                        forms_count: document.querySelectorAll('form').length,
                        fields,
                        buttons,
                        navigation_links: navLinks,
                        has_progress_or_help_indicator: hasProgress,
                        initial_body_text: bodyText,
                        initial_feedback_texts: initialFeedbackNodes,
                    };
                }"""
                )

                # Compute exact CSS contrast ratios and border radius numbers
                for field in dom_snapshot["fields"]:
                    bg_rgb = _parse_css_rgb(field.get("computed_bg_color"))
                    ph_rgb = _parse_css_rgb(field.get("placeholder_color"))
                    if field.get("placeholder") and bg_rgb and ph_rgb:
                        field["placeholder_contrast_ratio"] = round(
                            compute_contrast_ratio(ph_rgb, bg_rgb), 2
                        )
                    else:
                        field["placeholder_contrast_ratio"] = None

                for btn in dom_snapshot["buttons"]:
                    btn["border_radius_px"] = _parse_px(btn.get("border_radius"))
                    btn["bg_rgb"] = _parse_css_rgb(btn.get("background_color"))
                    btn["fg_rgb"] = _parse_css_rgb(btn.get("color"))
                    if btn["bg_rgb"] and btn["fg_rgb"]:
                        btn["contrast_ratio"] = round(
                            compute_contrast_ratio(btn["fg_rgb"], btn["bg_rgb"]), 2
                        )
                    else:
                        btn["contrast_ratio"] = None

                # Safe predefined task simulation: click primary submit button on empty form
                empty_submit_test: dict[str, Any] = {
                    "clicked_button_text": None,
                    "native_invalid_count": 0,
                    "aria_invalid_count": 0,
                    "visible_feedback_added": False,
                    "feedback_messages": [],
                    "dom_text_changed": False,
                    "navigation_occurred": False,
                    "console_errors": [],
                    "feedback_detected": False,
                }

                submit_locator = page.locator(
                    'button[type="submit"], input[type="submit"]'
                ).first
                if submit_locator.count() == 0:
                    submit_locator = page.locator("button").first

                if submit_locator.count() > 0:
                    before_url = page.url
                    before_text = dom_snapshot["initial_body_text"]
                    before_fb = set(dom_snapshot["initial_feedback_texts"])
                    clicked_text = (submit_locator.inner_text() or "").strip()
                    empty_submit_test["clicked_button_text"] = clicked_text or "submit"

                    submit_locator.click(timeout=3000)
                    page.wait_for_timeout(300)

                    after_state: dict[str, Any] = page.evaluate(
                        """() => {
                        const feedbackSelector = '[role="alert"], [aria-live], .error, .invalid, .feedback, .success, .validation-message, .status-message';
                        const fbTexts = Array.from(document.querySelectorAll(feedbackSelector))
                            .map((n) => (n.innerText || '').trim())
                            .filter((t) => t.length > 0);
                        return {
                            body_text: (document.body.innerText || '').trim(),
                            native_invalid_count: document.querySelectorAll(':invalid').length,
                            aria_invalid_count: document.querySelectorAll('[aria-invalid="true"]').length,
                            feedback_texts: fbTexts,
                        };
                    }"""
                    )
                    new_fb = [t for t in after_state["feedback_texts"] if t not in before_fb]
                    dom_changed = after_state["body_text"] != before_text
                    nav_occurred = page.url != before_url
                    native_inv = int(after_state["native_invalid_count"])
                    aria_inv = int(after_state["aria_invalid_count"])

                    empty_submit_test.update(
                        {
                            "native_invalid_count": native_inv,
                            "aria_invalid_count": aria_inv,
                            "visible_feedback_added": bool(new_fb),
                            "feedback_messages": new_fb,
                            "dom_text_changed": dom_changed,
                            "navigation_occurred": nav_occurred,
                            "console_errors": list(console_errors),
                            "feedback_detected": bool(
                                new_fb or dom_changed or native_inv > 0 or aria_inv > 0 or nav_occurred
                            ),
                        }
                    )

                dom_snapshot.pop("initial_body_text", None)
                return {
                    "allowed": True,
                    "url": normalized,
                    "error": None,
                    **dom_snapshot,
                    "empty_submit_test": empty_submit_test,
                    "console_errors": console_errors,
                }
            finally:
                browser.close()
    except Exception as exc:
        return {
            "allowed": True,
            "url": normalized,
            "error": f"Playwright inspection failed: {exc}",
            "console_errors": console_errors,
        }
