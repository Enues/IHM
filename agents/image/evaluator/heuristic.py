"""Heuristic Evaluation Agent: deterministic checks grounded in Nielsen's usability heuristics."""
#get rules from checks

from __future__ import annotations

from typing import Any

from checks.heuristics import check_heuristics
from state import EvaluatorState, UsabilityIssue


def analyze_heuristics(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: evaluate required indicators, label clarity, and visible feedback cues."""
    elements = state.get("detected_elements", [])
    existing = list(state.get("raw_findings", []))

    raw_new = check_heuristics(elements)
    stamped: list[UsabilityIssue] = []
    for idx, issue in enumerate(raw_new, start=1):
        stamped.append(
            issue.model_copy(
                update={
                    "id": f"RAW-HEUR-{idx:02d}",
                    "source_agent": "heuristic",
                }
            )
        )

    return {"raw_findings": [*existing, *stamped]}
