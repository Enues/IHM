"""LangGraph Coordinator: stateful multi-agent workflow with conditional Interaction routing."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal, Optional

from langgraph.graph import END, START, StateGraph

from agents.image.evaluator.accessibility import analyze_accessibility
from agents.image.evaluator.heuristic import analyze_heuristics
from agents.image.evaluator.layout import analyze_layout
from agents.image.perception import perceive_interface
from agents.recommender.recommendation import enrich_recommendations
from agents.reviewer.validation import validate_findings
from agents.url_interaction.interaction import simulate_interaction
from state import EvaluatorState, UsabilityIssue, create_initial_state

logger = logging.getLogger(__name__)


def route_after_analysis(state: EvaluatorState) -> Literal["interaction", "recommendation"]:
    """Route to Playwright Interaction Agent only when a live/demo URL is supplied."""
    if (state.get("input_url") or "").strip():
        return "interaction"
    return "recommendation"


def optional_vlm_enrichment(state: EvaluatorState) -> dict[str, Any]:
    """Optional VLM hook (disabled by default) for ambiguous visual relationships."""
    if not state.get("enable_vlm", False):
        return {}

    provider = os.getenv("VLM_PROVIDER", "").strip().lower()
    has_creds = bool(
        os.getenv("OPENAI_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("VLM_BASE_URL")
    )
    if not has_creds and provider != "mock":
        logger.info("VLM enhancement enabled, but no VLM API key/endpoint configured; skipping gracefully.")
        return {}

    try:
        from evaluation.baseline_vlm import run_vlm_baseline

        vlm_issues = run_vlm_baseline(
            state["input_image_path"],
            provider=provider or None,
        )
        validated_vlm: list[UsabilityIssue] = []
        for idx, issue in enumerate(vlm_issues, start=1):
            validated_vlm.append(
                UsabilityIssue.model_validate(
                    {
                        **issue.model_dump(),
                        "id": f"RAW-VLM-{idx:02d}",
                        "verification_status": "vlm_assisted_needs_human_review",
                        "is_possible_issue": True,
                        "limitation_note": issue.limitation_note
                        or "VLM-assisted visual inference requires human or DOM verification.",
                        "source_agent": "vlm_optional",
                    }
                )
            )
        existing = list(state.get("raw_findings", []))
        return {"raw_findings": [*existing, *validated_vlm]}
    except Exception as exc:
        logger.warning("Optional VLM enrichment skipped due to error: %s", exc)
        return {}


def build_evaluator_graph():
    """Build and compile the LangGraph StateGraph for the multi-agent usability evaluator."""
    graph = StateGraph(EvaluatorState)

    graph.add_node("perception", perceive_interface)
    graph.add_node("layout", analyze_layout)
    graph.add_node("accessibility", analyze_accessibility)
    graph.add_node("heuristic", analyze_heuristics)
    graph.add_node("interaction", simulate_interaction)
    graph.add_node("vlm_enrichment", optional_vlm_enrichment)
    graph.add_node("recommendation", enrich_recommendations)
    graph.add_node("validation", validate_findings)

    graph.add_edge(START, "perception")
    graph.add_edge("perception", "layout")
    graph.add_edge("layout", "accessibility")
    graph.add_edge("accessibility", "heuristic")

    graph.add_conditional_edges(
        "heuristic",
        route_after_analysis,
        {
            "interaction": "interaction",
            "recommendation": "vlm_enrichment",
        },
    )
    graph.add_edge("interaction", "vlm_enrichment")
    graph.add_edge("vlm_enrichment", "recommendation")
    graph.add_edge("recommendation", "validation")
    graph.add_edge("validation", END)

    return graph.compile()


_COMPILED_GRAPH = None


def _get_compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_evaluator_graph()
    return _COMPILED_GRAPH


def run_usability_evaluation(
    image_path: str,
    url: Optional[str] = None,
    enable_vlm: bool = False,
    output_dir: Optional[str] = None,
    run_id: Optional[str] = None,
) -> EvaluatorState:
    """Execute the full LangGraph usability evaluation pipeline and return final EvaluatorState."""
    initial_state = create_initial_state(
        input_image_path=image_path,
        input_url=url,
        run_id=run_id,
        output_dir=output_dir,
        enable_vlm=enable_vlm,
    )
    app = _get_compiled_graph()
    final_state: EvaluatorState = app.invoke(initial_state)

    # Objective 09 hook: render visual annotation & JSON/HTML/MD reports when output_dir is given
    if output_dir:
        try:
            from reports.renderer import render_reports

            rendered = render_reports(final_state, output_dir)
            final_state["annotated_image_path"] = rendered["annotated_image_path"]
            final_state["report_paths"] = rendered["report_paths"]
        except ImportError:
            pass

    return final_state
