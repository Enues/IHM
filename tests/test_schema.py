"""Unit tests for Pydantic models, epistemic humility enforcement, and LangGraph state."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from state import (
    ISSUE_CATEGORIES,
    UIElement,
    UsabilityIssue,
    UsabilityReport,
    create_initial_state,
)


def test_ui_element_valid_and_invalid_bbox() -> None:
    el = UIElement(
        id="el-01",
        type="button",
        bbox=(100, 200, 140, 44),
        text="SUBMIT",
        ocr_confidence=0.95,
        dominant_colors=[(26, 102, 204), (255, 255, 255)],
        border_radius_estimate=0.0,
        metadata={"is_uppercase": True},
    )
    assert el.id == "el-01"
    assert el.bbox == (100, 200, 140, 44)

    with pytest.raises(ValidationError):
        UIElement(id="el-bad", type="button", bbox=(10, 10, 0, 44))

    with pytest.raises(ValidationError):
        UIElement(id="el-neg", type="input", bbox=(-5, 10, 100, 40))

    with pytest.raises(ValidationError):
        UIElement(id="el-conf", type="label", bbox=(0, 0, 50, 20), ocr_confidence=1.5)


def test_usability_issue_strict_schema_enforcement() -> None:
    issue = UsabilityIssue(
        id="U-01",
        category="missing_required_indicator",
        claim="Form fields lack required-field indicators.",
        evidence="Detected 4 form labels (Name, Date, Email, Program) with 0 '*' or 'required' markers.",
        severity="High",
        recommendation="Mark required fields with '*' and add HTML required / aria-required='true'.",
        confidence=0.92,
        verification_status="heuristic_rule_match",
        bbox=(300, 180, 680, 320),
        element_ids=["el-05", "el-06"],
        source_agent="heuristic",
    )
    assert issue.is_possible_issue is False
    assert issue.severity == "High"

    # Blank claim must fail
    with pytest.raises(ValidationError):
        UsabilityIssue(
            id="U-01",
            category="missing_required_indicator",
            claim="   ",
            evidence="Measured evidence",
            severity="High",
            recommendation="Fix it",
            confidence=0.8,
            verification_status="heuristic_rule_match",
        )

    # Blank evidence must fail
    with pytest.raises(ValidationError):
        UsabilityIssue(
            id="U-01",
            category="missing_required_indicator",
            claim="Missing indicator",
            evidence="",
            severity="High",
            recommendation="Fix it",
            confidence=0.8,
            verification_status="heuristic_rule_match",
        )

    # Invalid severity scale must fail
    with pytest.raises(ValidationError):
        UsabilityIssue(
            id="U-01",
            category="missing_required_indicator",
            claim="Missing indicator",
            evidence="Concrete facts",
            severity="Critical",  # type: ignore[arg-type]
            recommendation="Fix it",
            confidence=0.8,
            verification_status="heuristic_rule_match",
        )


def test_epistemic_humility_validation() -> None:
    # Missing limitation_note on possible_issue_needs_human_review must fail
    with pytest.raises(ValidationError):
        UsabilityIssue(
            id="U-04",
            category="missing_feedback",
            claim="Possible issue: No visible validation or confirmation feedback.",
            evidence="No status banner or progress bar detected in screenshot.",
            severity="High",
            recommendation="Add inline validation feedback and status regions.",
            confidence=0.65,
            verification_status="possible_issue_needs_human_review",
        )

    # With limitation_note it succeeds and automatically marks is_possible_issue=True
    possible = UsabilityIssue(
        id="U-04",
        category="missing_feedback",
        claim="Possible issue: No visible validation or confirmation feedback.",
        evidence="No status banner or progress bar detected in screenshot.",
        severity="High",
        recommendation="Add inline validation feedback and status regions.",
        confidence=0.65,
        verification_status="possible_issue_needs_human_review",
        limitation_note="Screenshot-only evidence cannot verify dynamic feedback after clicking Submit.",
    )
    assert possible.is_possible_issue is True
    assert possible.limitation_note is not None


def test_usability_report_json_roundtrip() -> None:
    issue = UsabilityIssue(
        id="U-02",
        category="button_inconsistency",
        claim="Action buttons use inconsistent shapes and colors.",
        evidence="SUBMIT border_radius=0.0px rgb(26,102,204) vs Cancel border_radius=24.0px rgb(22,160,133).",
        severity="Medium",
        recommendation="Standardize button border-radius and establish clear primary/secondary styling.",
        confidence=0.90,
        verification_status="measured_from_pixels",
        bbox=(440, 560, 320, 50),
        source_agent="layout",
    )
    report = UsabilityReport(
        run_id="run-test-01",
        input_image_path="data/examples/university_reg.png",
        generated_at="2026-12-14T20:00:00+00:00",
        summary={"total": 1, "High": 0, "Medium": 1, "Low": 0, "possible_issues": 0},
        issues=[issue],
    )
    raw_json = report.model_dump_json(indent=2)
    restored = UsabilityReport.model_validate_json(raw_json)
    assert restored.run_id == "run-test-01"
    assert len(restored.issues) == 1
    assert restored.issues[0].id == "U-02"


def test_create_initial_state_defaults() -> None:
    state = create_initial_state("data/examples/university_reg.png")
    assert state["input_image_path"] == "data/examples/university_reg.png"
    assert state["input_url"] is None
    assert state["enable_vlm"] is False
    assert state["detected_elements"] == []
    assert state["raw_findings"] == []
    assert state["validated_findings"] == []
    assert state["browser_evidence"] is None
    assert state["annotated_image_path"] is None
    assert state["report_paths"] == {}
    assert state["run_id"].startswith("run-")
    assert "missing_required_indicator" in ISSUE_CATEGORIES
