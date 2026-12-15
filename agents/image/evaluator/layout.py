"""Layout Analysis Agent: alignment, spacing, label proximity, and button style consistency."""

from __future__ import annotations

from typing import Any

from checks.geometry import check_geometry
from checks.style_consistency import check_button_style_consistency
from state import EvaluatorState, UsabilityIssue


def analyze_layout(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: analyze spatial layout geometry and sibling button consistency."""
    elements = state.get("detected_elements", [])
    existing = list(state.get("raw_findings", []))

    raw_new: list[UsabilityIssue] = []
    raw_new.extend(check_geometry(elements, include_target_sizes=False))
    raw_new.extend(check_button_style_consistency(elements))

    stamped: list[UsabilityIssue] = []
    for idx, issue in enumerate(raw_new, start=1):
        stamped.append(
            issue.model_copy(
                update={
                    "id": f"RAW-LAYOUT-{idx:02d}",
                    "source_agent": "layout",
                }
            )
        )

    return {"raw_findings": [*existing, *stamped]}
