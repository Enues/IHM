"""Accessibility Agent: WCAG pixel contrast sampling and minimum interactive target sizes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from checks.contrast import check_contrast
from checks.geometry import check_target_sizes
from state import EvaluatorState, UsabilityIssue


def analyze_accessibility(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: run contrast and touch/pointer target-size accessibility checks."""
    image_path = Path(state["input_image_path"])
    if not image_path.exists():
        raise FileNotFoundError(f"Input screenshot not found: {image_path}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"OpenCV failed to decode image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    elements = state.get("detected_elements", [])
    existing = list(state.get("raw_findings", []))

    raw_new: list[UsabilityIssue] = []
    raw_new.extend(check_contrast(image_rgb, elements))
    raw_new.extend(check_target_sizes(elements, min_width=44, min_height=44))

    stamped: list[UsabilityIssue] = []
    for idx, issue in enumerate(raw_new, start=1):
        stamped.append(
            issue.model_copy(
                update={
                    "id": f"RAW-A11Y-{idx:02d}",
                    "source_agent": "accessibility",
                }
            )
        )

    return {"raw_findings": [*existing, *stamped]}
