"""Shared Pydantic data models and LangGraph state schema for the Usability Evaluator."""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

Severity = Literal["High", "Medium", "Low"]

VerificationStatus = Literal[
    "verified_by_dom",
    "measured_from_pixels",
    "heuristic_rule_match",
    "vlm_assisted_needs_human_review",
    "possible_issue_needs_human_review",
]

ElementType = Literal[
    "button",
    "input",
    "select",
    "label",
    "header",
    "link",
    "text",
    "container",
    "icon",
    "unknown",
]

ISSUE_CATEGORIES: tuple[str, ...] = (
    "missing_required_indicator",
    "button_inconsistency",
    "low_contrast",
    "missing_feedback",
    "target_size",
    "alignment_spacing",
    "ambiguous_label",
    "missing_progress_or_help",
    "navigation_clarity",
)

UNCERTAIN_STATUSES: tuple[str, ...] = (
    "possible_issue_needs_human_review",
    "vlm_assisted_needs_human_review",
)


def _validate_bbox_tuple(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    if x < 0 or y < 0:
        raise ValueError(f"Bounding box origin must be non-negative, got ({x}, {y})")
    if w <= 0 or h <= 0:
        raise ValueError(f"Bounding box width and height must be positive, got ({w}, {h})")
    return (int(x), int(y), int(w), int(h))


class UIElement(BaseModel):
    """A visual or textual UI region detected from a screenshot."""

    id: str = Field(..., description="Unique element identifier, e.g. 'el-01'.")
    type: ElementType
    bbox: tuple[int, int, int, int] = Field(
        ..., description="Bounding box as (x, y, w, h) in pixels."
    )
    text: str = Field(default="")
    ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    dominant_colors: list[tuple[int, int, int]] = Field(default_factory=list)
    border_radius_estimate: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _non_empty_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("UIElement.id must be non-empty")
        return cleaned

    @field_validator("bbox")
    @classmethod
    def _valid_bbox(cls, value: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return _validate_bbox_tuple(value)

    @field_validator("dominant_colors")
    @classmethod
    def _valid_rgb_colors(
        cls, colors: list[tuple[int, int, int]]
    ) -> list[tuple[int, int, int]]:
        validated: list[tuple[int, int, int]] = []
        for rgb in colors:
            if len(rgb) != 3 or any(not (0 <= int(c) <= 255) for c in rgb):
                raise ValueError(f"Invalid RGB color tuple: {rgb}")
            validated.append((int(rgb[0]), int(rgb[1]), int(rgb[2])))
        return validated


class UsabilityIssue(BaseModel):
    """Strict schema for a single reported usability finding (Core Design Rules #1 & #2)."""

    id: str = Field(..., description="Issue identifier, e.g. 'U-01' or provisional 'RAW-...'.")
    category: str = Field(..., description="Canonical usability issue category.")
    claim: str = Field(..., description="Clear statement of the usability problem.")
    evidence: str = Field(..., description="Concrete measured facts supporting the claim.")
    evidence_metrics: dict[str, Any] = Field(default_factory=dict)
    severity: Severity
    recommendation: str = Field(..., description="Concrete, actionable fix.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    verification_status: VerificationStatus
    is_possible_issue: bool = False
    limitation_note: Optional[str] = None
    bbox: Optional[tuple[int, int, int, int]] = None
    element_ids: list[str] = Field(default_factory=list)
    source_agent: str = Field(default="unknown")

    @field_validator("bbox")
    @classmethod
    def _valid_optional_bbox(
        cls, value: Optional[tuple[int, int, int, int]]
    ) -> Optional[tuple[int, int, int, int]]:
        if value is None:
            return None
        return _validate_bbox_tuple(value)

    @model_validator(mode="after")
    def _enforce_core_design_rules(self) -> "UsabilityIssue":
        for field_name in ("id", "category", "claim", "evidence", "recommendation"):
            raw = getattr(self, field_name)
            cleaned = raw.strip() if isinstance(raw, str) else ""
            if not cleaned:
                raise ValueError(f"UsabilityIssue.{field_name} must be a non-empty string")
            setattr(self, field_name, cleaned)

        if self.verification_status in UNCERTAIN_STATUSES:
            self.is_possible_issue = True

        if self.is_possible_issue:
            note = (self.limitation_note or "").strip()
            if not note:
                raise ValueError(
                    "Epistemic Humility violation: issues marked as possible/needs_human_review "
                    "must provide a non-empty limitation_note."
                )
            self.limitation_note = note
        elif self.limitation_note is not None:
            self.limitation_note = self.limitation_note.strip() or None

        return self


class UsabilityReport(BaseModel):
    """Canonical JSON report model serving as source of truth for HTML and Markdown outputs."""

    run_id: str
    input_image_path: str
    input_url: Optional[str] = None
    generated_at: str
    summary: dict[str, int] = Field(default_factory=dict)
    browser_evidence: Optional[dict[str, Any]] = None
    issues: list[UsabilityIssue] = Field(default_factory=list)
    annotated_image_path: Optional[str] = None


class EvaluatorState(TypedDict):
    """Typed LangGraph state passed across all specialist agents."""

    input_image_path: str
    input_url: Optional[str]
    run_id: str
    output_dir: Optional[str]
    enable_vlm: bool
    detected_elements: list[UIElement]
    raw_findings: list[UsabilityIssue]
    browser_evidence: Optional[dict[str, Any]]
    validated_findings: list[UsabilityIssue]
    annotated_image_path: Optional[str]
    report_paths: dict[str, str]


def create_initial_state(
    input_image_path: str,
    input_url: Optional[str] = None,
    run_id: Optional[str] = None,
    output_dir: Optional[str] = None,
    enable_vlm: bool = False,
) -> EvaluatorState:
    """Create a cleanly initialized EvaluatorState with deterministic defaults."""
    return {
        "input_image_path": str(input_image_path),
        "input_url": input_url,
        "run_id": run_id or f"run-{uuid4().hex[:8]}",
        "output_dir": output_dir,
        "enable_vlm": bool(enable_vlm),
        "detected_elements": [],
        "raw_findings": [],
        "browser_evidence": None,
        "validated_findings": [],
        "annotated_image_path": None,
        "report_paths": {},
    }
