"""End-to-end integration tests for the LangGraph pipeline, Playwright DOM mode, CLI, and evaluation suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import app
from agents.coordinator.graph import run_usability_evaluation
from evaluation.baseline_vlm import compare_agentic_vs_baseline, run_vlm_baseline
from evaluation.metrics import evaluate_dataset
from state import UsabilityReport


def test_pipeline_screenshot_only_university_reg(tmp_path: Path) -> None:
    result = run_usability_evaluation(
        image_path="data/examples/university_reg.png",
        output_dir=str(tmp_path),
        run_id="e2e-shot",
    )

    findings = result["validated_findings"]
    assert len(findings) >= 4
    assert [f.id for f in findings] == [f"U-{i:02d}" for i in range(1, len(findings) + 1)]

    categories = {f.category for f in findings}
    assert {"missing_required_indicator", "button_inconsistency", "low_contrast", "missing_feedback"} <= categories

    # Verify strict Core Design Rules #1 and #2 on every issue
    for issue in findings:
        assert issue.claim.strip()
        assert issue.evidence.strip()
        assert issue.severity in {"High", "Medium", "Low"}
        assert issue.recommendation.strip()
        assert 0.0 <= issue.confidence <= 1.0

    # Screenshot-only missing_feedback must obey Epistemic Humility
    fb_issues = [f for f in findings if f.category == "missing_feedback"]
    assert len(fb_issues) == 1
    assert fb_issues[0].is_possible_issue is True
    assert fb_issues[0].verification_status == "possible_issue_needs_human_review"
    assert fb_issues[0].limitation_note

    # Verify JSON, HTML, Markdown, and annotated PNG outputs
    ann_path = Path(result["annotated_image_path"])
    json_path = Path(result["report_paths"]["json"])
    html_path = Path(result["report_paths"]["html"])
    md_path = Path(result["report_paths"]["md"])
    for p in (ann_path, json_path, html_path, md_path):
        assert p.exists() and p.stat().st_size > 0

    report = UsabilityReport.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert report.run_id == "e2e-shot"
    assert len(report.issues) == len(findings)

    orig = np.array(Image.open("data/examples/university_reg.png").convert("RGB"))
    anno = np.array(Image.open(ann_path).convert("RGB"))
    assert orig.shape == anno.shape and np.any(orig != anno)


def test_pipeline_with_playwright_url_university_reg(tmp_path: Path) -> None:
    demo_url = Path("browser/demo_pages/university_reg.html").resolve().as_uri()
    result = run_usability_evaluation(
        image_path="data/examples/university_reg.png",
        url=demo_url,
        output_dir=str(tmp_path),
        run_id="e2e-dom",
    )

    ev = result["browser_evidence"]
    assert ev is not None
    assert ev["allowed"] is True
    assert ev["empty_submit_test"]["feedback_detected"] is False

    findings = result["validated_findings"]
    fb_issues = [f for f in findings if f.category == "missing_feedback"]
    assert len(fb_issues) == 1
    assert fb_issues[0].verification_status == "verified_by_dom"
    assert fb_issues[0].is_possible_issue is False
    assert any(f.verification_status == "verified_by_dom" for f in findings)


def test_pipeline_reproducibility() -> None:
    r1 = run_usability_evaluation("data/examples/university_reg.png", run_id="rep-1")
    r2 = run_usability_evaluation("data/examples/university_reg.png", run_id="rep-2")
    sig1 = [(f.id, f.category, f.severity, f.verification_status) for f in r1["validated_findings"]]
    sig2 = [(f.id, f.category, f.severity, f.verification_status) for f in r2["validated_findings"]]
    assert sig1 == sig2


def test_cli_entrypoint(tmp_path: Path) -> None:
    code = app.run_cli(
        [
            "--image",
            "data/examples/university_reg.png",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "e2e-cli",
        ]
    )
    assert code == 0
    for fname in (
        "annotated_e2e-cli.png",
        "report_e2e-cli.json",
        "report_e2e-cli.html",
        "report_e2e-cli.md",
    ):
        assert (tmp_path / fname).exists()


def test_evaluation_metrics_and_baseline() -> None:
    metrics = evaluate_dataset("data/examples/ground_truth.json", use_urls=False, repeats=2)
    assert len(metrics["per_example"]) >= 5
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert metrics["f1"] >= 0.80
    assert metrics["reproducibility"]["exact_match_rate"] == 1.0
    assert metrics["actionability"]["mean"] >= 4.0

    vlm_issues = run_vlm_baseline("data/examples/university_reg.png", provider="mock")
    assert len(vlm_issues) >= 1
    assert all(i.verification_status == "vlm_assisted_needs_human_review" for i in vlm_issues)

    comp = compare_agentic_vs_baseline("data/examples/ground_truth.json", provider="mock")
    assert comp["agentic"]["f1"] > comp["baseline_vlm"]["f1"]
