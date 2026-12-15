"""Single-VLM baseline runner with documented prompt and configurable provider adapter."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Optional

import httpx

from evaluation.metrics import evaluate_dataset, evaluate_predictions_against_ground_truth
from state import ISSUE_CATEGORIES, UsabilityIssue

SINGLE_VLM_SYSTEM_PROMPT = """You are an expert Human-Computer Interaction (HCI) and accessibility evaluator.
Inspect the provided graphical user interface screenshot and identify concrete usability issues.

You MUST return ONLY a valid JSON object with an "issues" array. Each issue object MUST include:
- "category": one of ["missing_required_indicator", "button_inconsistency", "low_contrast", "missing_feedback", "target_size", "alignment_spacing", "ambiguous_label", "missing_progress_or_help", "navigation_clarity"]
- "claim": concise statement of the usability defect
- "evidence": concrete visual evidence observed in the screenshot
- "severity": one of ["High", "Medium", "Low"]
- "recommendation": concrete, actionable UI/CSS/HTML fix
- "confidence": float between 0.0 and 1.0
- "bbox": [x, y, w, h] pixel bounding box or null if page-wide
- "limitation_note": explicit note describing what cannot be verified from a static screenshot alone

Be epistemically humble: if dynamic behavior (e.g. post-submit feedback) cannot be confirmed from a screenshot, state that clearly in limitation_note.
"""

SINGLE_VLM_USER_PROMPT = (
    "Evaluate this interface screenshot for usability, layout consistency, accessibility, "
    "and Nielsen heuristic defects. Output strictly valid JSON matching the required schema."
)


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("issues"), list):
        return data["issues"]
    if isinstance(data, list):
        return data
    return []


def _parse_vlm_issues(raw_items: list[dict[str, Any]]) -> list[UsabilityIssue]:
    parsed: list[UsabilityIssue] = []
    for idx, item in enumerate(raw_items, start=1):
        category = str(item.get("category") or "ambiguous_label").strip()
        if category not in ISSUE_CATEGORIES:
            category = "ambiguous_label"
        severity = item.get("severity", "Medium")
        if severity not in ("High", "Medium", "Low"):
            severity = "Medium"

        raw_bbox = item.get("bbox")
        bbox = None
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            try:
                bx, by, bw, bh = [int(v) for v in raw_bbox]
                if bx >= 0 and by >= 0 and bw > 0 and bh > 0:
                    bbox = (bx, by, bw, bh)
            except (TypeError, ValueError):
                bbox = None

        parsed.append(
            UsabilityIssue(
                id=f"VLM-{idx:02d}",
                category=category,
                claim=str(item.get("claim") or "Possible visual usability issue."),
                evidence=str(item.get("evidence") or "Single-VLM visual inspection of screenshot."),
                severity=severity,
                recommendation=str(
                    item.get("recommendation") or "Review and align this UI component with WCAG and HCI heuristics."
                ),
                confidence=max(0.0, min(1.0, float(item.get("confidence", 0.6)))),
                verification_status="vlm_assisted_needs_human_review",
                is_possible_issue=True,
                limitation_note=str(
                    item.get("limitation_note")
                    or "Single-VLM visual inference lacks pixel measurement and live DOM verification; human review required."
                ),
                bbox=bbox,
                source_agent="baseline_vlm",
            )
        )
    return parsed


def _mock_vlm_response(image_path: str) -> list[dict[str, Any]]:
    """Offline deterministic mock baseline simulating a typical single-VLM output without pixel/DOM tools."""
    stem = Path(image_path).stem.lower()
    if "clean" in stem:
        # Typical single-VLM tendency to occasionally hallucinate a minor polish note
        return [
            {
                "category": "ambiguous_label",
                "claim": "Possible issue: Form visual hierarchy could be clearer.",
                "evidence": "Single-VLM visual impression of form layout.",
                "severity": "Low",
                "recommendation": "Consider adding subtle section dividers.",
                "confidence": 0.52,
                "bbox": None,
                "limitation_note": "Single-VLM visual guess without pixel measurements or DOM verification.",
            }
        ]
    return [
        {
            "category": "missing_required_indicator",
            "claim": "Possible issue: Form appears to omit required-field indicators.",
            "evidence": "Single-VLM visual scan did not observe '*' markers near form labels.",
            "severity": "High",
            "recommendation": "Indicate required fields clearly.",
            "confidence": 0.64,
            "bbox": None,
            "limitation_note": "Inferred visually by single VLM without OCR or DOM attribute verification.",
        },
        {
            "category": "button_inconsistency",
            "claim": "Possible issue: Action buttons appear visually mismatched.",
            "evidence": "Single-VLM visual impression of differing button styles.",
            "severity": "Medium",
            "recommendation": "Make button shapes and colors more consistent.",
            "confidence": 0.61,
            "bbox": None,
            "limitation_note": "Inferred visually by single VLM without pixel border-radius or color measurement.",
        },
    ]


def _call_openai_compatible(
    image_b64: str,
    api_key: str,
    base_url: str,
    model: str,
) -> list[dict[str, Any]]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SINGLE_VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": SINGLE_VLM_USER_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    with httpx.Client(timeout=45.0) as client:
        resp = client.post(endpoint, json=payload, headers=headers)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
    return _extract_json_array(content)


def _call_gemini(image_b64: str, api_key: str, model: str) -> list[dict[str, Any]]:
    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"{SINGLE_VLM_SYSTEM_PROMPT}\n\n{SINGLE_VLM_USER_PROMPT}"},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(endpoint, json=payload)
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_array(text)


def run_vlm_baseline(
    image_path: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> list[UsabilityIssue]:
    """Run the single-VLM baseline evaluator on a screenshot using a configured provider or offline mock."""
    img_file = Path(image_path)
    if not img_file.exists():
        raise FileNotFoundError(f"Screenshot not found for VLM baseline: {img_file}")

    chosen_provider = (provider or os.getenv("VLM_PROVIDER", "mock")).strip().lower()
    image_b64 = base64.b64encode(img_file.read_bytes()).decode("ascii")

    if chosen_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY must be set when VLM_PROVIDER='openai'.")
        raw = _call_openai_compatible(
            image_b64=image_b64,
            api_key=api_key,
            base_url=os.getenv("VLM_BASE_URL", "https://api.openai.com/v1"),
            model=model or os.getenv("VLM_MODEL", "gpt-4o-mini"),
        )
    elif chosen_provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY must be set when VLM_PROVIDER='gemini'.")
        raw = _call_gemini(
            image_b64=image_b64,
            api_key=api_key,
            model=model or os.getenv("VLM_MODEL", "gemini-2.0-flash"),
        )
    elif chosen_provider == "openai_compatible":
        base_url = os.getenv("VLM_BASE_URL", "http://localhost:11434/v1").strip()
        raw = _call_openai_compatible(
            image_b64=image_b64,
            api_key=os.getenv("VLM_API_KEY", ""),
            base_url=base_url,
            model=model or os.getenv("VLM_MODEL", "llava"),
        )
    else:
        raw = _mock_vlm_response(str(img_file))

    return _parse_vlm_issues(raw)


def compare_agentic_vs_baseline(
    ground_truth_path: str = "data/examples/ground_truth.json",
    provider: Optional[str] = None,
    use_urls: bool = False,
) -> dict[str, Any]:
    """Run both the coordinated multi-agent evaluator and single-VLM baseline on the same dataset."""
    gt_data = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    agentic_metrics = evaluate_dataset(
        ground_truth_path=ground_truth_path,
        use_urls=use_urls,
        repeats=2,
    )

    baseline_preds: dict[str, list[UsabilityIssue]] = {}
    baseline_runs: dict[str, list[list[UsabilityIssue]]] = {}
    for ex in gt_data.get("examples", []):
        ex_id = ex["id"]
        r1 = run_vlm_baseline(ex["image_path"], provider=provider)
        r2 = run_vlm_baseline(ex["image_path"], provider=provider)
        baseline_preds[ex_id] = r1
        baseline_runs[ex_id] = [r1, r2]

    baseline_metrics = evaluate_predictions_against_ground_truth(
        predictions_by_example=baseline_preds,
        ground_truth_data=gt_data,
        reproducibility_runs=baseline_runs,
    )

    return {
        "agentic": agentic_metrics,
        "baseline_vlm": baseline_metrics,
    }
