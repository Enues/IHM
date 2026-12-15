"""Validation Agent: strict schema audit, cross-agent deduplication, DOM upgrade, and Epistemic Humility."""

from __future__ import annotations

import re
from typing import Any, Optional

from state import UNCERTAIN_STATUSES, EvaluatorState, Severity, UsabilityIssue

FORM_WIDE_CATEGORIES: set[str] = {
    "missing_required_indicator",
    "missing_feedback",
    "button_inconsistency",
    "missing_progress_or_help",
}

SEVERITY_RANK: dict[Severity, int] = {"High": 0, "Medium": 1, "Low": 2}

VERIFICATION_PRIORITY: dict[str, int] = {
    "verified_by_dom": 5,
    "measured_from_pixels": 4,
    "heuristic_rule_match": 3,
    "vlm_assisted_needs_human_review": 2,
    "possible_issue_needs_human_review": 1,
}


def compute_bbox_iou(
    box_a: Optional[tuple[int, int, int, int]],
    box_b: Optional[tuple[int, int, int, int]],
) -> float:
    """Compute Intersection-over-Union (IoU) between two (x, y, w, h) bounding boxes."""
    if not box_a or not box_b:
        return 0.0
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _centers_overlap(
    box_a: Optional[tuple[int, int, int, int]],
    box_b: Optional[tuple[int, int, int, int]],
) -> bool:
    if not box_a or not box_b:
        return False
    for inner, outer in ((box_a, box_b), (box_b, box_a)):
        cx = inner[0] + inner[2] / 2.0
        cy = inner[1] + inner[3] / 2.0
        if outer[0] <= cx <= outer[0] + outer[2] and outer[1] <= cy <= outer[1] + outer[3]:
            return True
    return False


def _should_merge(a: UsabilityIssue, b: UsabilityIssue) -> bool:
    if a.category != b.category:
        return False
    if a.category in FORM_WIDE_CATEGORIES:
        return True
    if set(a.element_ids) & set(b.element_ids):
        return True
    if compute_bbox_iou(a.bbox, b.bbox) >= 0.25 or _centers_overlap(a.bbox, b.bbox):
        return True
    return False


def _strip_possible_prefix(claim: str) -> str:
    cleaned = re.sub(r"^\s*possible\s+issue\s*:\s*", "", claim, flags=re.IGNORECASE).strip()
    if cleaned:
        return cleaned[0].upper() + cleaned[1:]
    return claim.strip()


def _ensure_possible_prefix(claim: str) -> str:
    if "possible issue" in claim.lower():
        return claim.strip()
    return f"Possible issue: {claim.strip()}"


def _merge_cluster(cluster: list[UsabilityIssue]) -> UsabilityIssue:
    """Merge duplicate findings across agents, upgrading status when DOM evidence is present."""
    # Sort descending by verification priority, then confidence
    ranked = sorted(
        cluster,
        key=lambda item: (
            VERIFICATION_PRIORITY.get(item.verification_status, 0),
            item.confidence,
        ),
        reverse=True,
    )
    primary = ranked[0]

    best_severity: Severity = min(
        (item.severity for item in cluster),
        key=lambda sev: SEVERITY_RANK[sev],
    )

    # Combine unique evidence strings
    evidence_parts: list[str] = []
    for item in ranked:
        ev = item.evidence.strip()
        if ev and ev not in evidence_parts:
            evidence_parts.append(ev)
    merged_evidence = " | ".join(evidence_parts)

    # Merge structured metrics
    merged_metrics: dict[str, Any] = {}
    for item in reversed(ranked):
        merged_metrics.update(item.evidence_metrics)

    # Union element IDs deterministically
    merged_el_ids: list[str] = []
    for item in cluster:
        for eid in item.element_ids:
            if eid not in merged_el_ids:
                merged_el_ids.append(eid)

    # Prefer visual perception bbox when available, else first non-null bbox
    chosen_bbox = next(
        (item.bbox for item in cluster if item.bbox is not None and item.source_agent != "interaction"),
        next((item.bbox for item in cluster if item.bbox is not None), None),
    )

    # Combine contributing source agents
    sources = sorted({item.source_agent for item in cluster if item.source_agent})
    merged_source = "+".join(sources) if sources else primary.source_agent

    # Prefer longest concrete recommendation
    best_recommendation = max(
        (item.recommendation.strip() for item in cluster),
        key=len,
    )

    best_status = primary.verification_status
    best_confidence = min(1.0, max(item.confidence for item in cluster))

    if best_status == "verified_by_dom":
        claim = _strip_possible_prefix(primary.claim)
        is_possible = False
        limitation_note = None
    else:
        is_possible = primary.is_possible_issue or (best_status in UNCERTAIN_STATUSES)
        if is_possible:
            claim = _ensure_possible_prefix(primary.claim)
            limitation_note = (
                primary.limitation_note
                or next((i.limitation_note for i in cluster if i.limitation_note), None)
                or "Evidence from static screenshot analysis alone is inconclusive; verify via live DOM or manual review."
            )
        else:
            claim = primary.claim
            limitation_note = primary.limitation_note

    return UsabilityIssue(
        id=primary.id,
        category=primary.category,
        claim=claim,
        evidence=merged_evidence,
        evidence_metrics=merged_metrics,
        severity=best_severity,
        recommendation=best_recommendation,
        confidence=round(best_confidence, 3),
        verification_status=best_status,
        is_possible_issue=is_possible,
        limitation_note=limitation_note,
        bbox=chosen_bbox,
        element_ids=merged_el_ids,
        source_agent=merged_source,
    )


def validate_findings(state: EvaluatorState) -> dict[str, Any]:
    """LangGraph node: validate schema compliance, deduplicate, audit humility, and assign U-01..U-NN IDs."""
    raw_findings = state.get("raw_findings", [])

    # Step 1: Validate each raw finding through strict Pydantic schema
    sanitized: list[UsabilityIssue] = []
    for item in raw_findings:
        if isinstance(item, UsabilityIssue):
            sanitized.append(UsabilityIssue.model_validate(item.model_dump()))
        elif isinstance(item, dict):
            sanitized.append(UsabilityIssue.model_validate(item))

    # Step 2: Cluster overlapping/duplicate findings across agents
    clusters: list[list[UsabilityIssue]] = []
    for issue in sanitized:
        placed = False
        for cluster in clusters:
            if any(_should_merge(issue, existing) for existing in cluster):
                cluster.append(issue)
                placed = True
                break
        if not placed:
            clusters.append([issue])

    merged = [_merge_cluster(cluster) for cluster in clusters]

    # Step 3: Deterministic sort (High -> Medium -> Low, then vertical/horizontal position, then category)
    merged.sort(
        key=lambda item: (
            SEVERITY_RANK[item.severity],
            item.bbox[1] if item.bbox is not None else 10**9,
            item.bbox[0] if item.bbox is not None else 10**9,
            item.category,
            item.claim,
        )
    )

    # Step 4: Assign final sequential IDs U-01, U-02, ...
    validated: list[UsabilityIssue] = []
    for idx, issue in enumerate(merged, start=1):
        validated.append(
            UsabilityIssue.model_validate(
                {**issue.model_dump(), "id": f"U-{idx:02d}"}
            )
        )

    return {"validated_findings": validated}
