"""Research evaluation metrics: Precision, Recall, F1, Cohen's kappa, Actionability (1-5), Reproducibility."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Sequence

from agents.coordinator.graph import run_usability_evaluation
from agents.reviewer.validation import FORM_WIDE_CATEGORIES, compute_bbox_iou
from state import ISSUE_CATEGORIES, UsabilityIssue

ACTIONABLE_VERBS: tuple[str, ...] = (
    "add",
    "use",
    "set",
    "increase",
    "darken",
    "lighten",
    "align",
    "replace",
    "standardize",
    "unify",
    "provide",
    "implement",
    "update",
    "reduce",
    "adjust",
    "mark",
    "place",
)


def _center_inside(
    a: tuple[int, int, int, int] | None,
    b: tuple[int, int, int, int] | None,
) -> bool:
    if not a or not b:
        return False
    for inner, outer in ((a, b), (b, a)):
        cx = inner[0] + inner[2] / 2.0
        cy = inner[1] + inner[3] / 2.0
        if outer[0] <= cx <= outer[0] + outer[2] and outer[1] <= cy <= outer[1] + outer[3]:
            return True
    return False


def match_issues(
    predicted: list[UsabilityIssue],
    ground_truth: list[dict[str, Any]],
    iou_threshold: float = 0.20,
    require_category_match: bool = True,
    allow_global_category_match: bool = True,
) -> dict[str, Any]:
    """Greedy 1-to-1 matching between predicted issues and ground-truth entries using region + category rules."""
    candidates: list[tuple[float, int, int]] = []

    for p_idx, pred in enumerate(predicted):
        for g_idx, gt in enumerate(ground_truth):
            gt_cat = gt.get("category", "")
            if require_category_match and pred.category != gt_cat:
                continue

            gt_bbox = tuple(gt["bbox"]) if gt.get("bbox") else None
            iou = compute_bbox_iou(pred.bbox, gt_bbox)
            overlap_ok = (iou >= iou_threshold) or _center_inside(pred.bbox, gt_bbox)
            global_ok = allow_global_category_match and (pred.category in FORM_WIDE_CATEGORIES)

            if overlap_ok or global_ok:
                score = iou + (0.5 if overlap_ok else 0.0)
                candidates.append((score, p_idx, g_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_p: set[int] = set()
    matched_g: set[int] = set()
    matched_pairs: list[dict[str, Any]] = []

    for score, p_idx, g_idx in candidates:
        if p_idx in matched_p or g_idx in matched_g:
            continue
        matched_p.add(p_idx)
        matched_g.add(g_idx)
        matched_pairs.append(
            {
                "pred_id": predicted[p_idx].id,
                "gt_id": ground_truth[g_idx].get("id"),
                "category": predicted[p_idx].category,
                "match_score": round(score, 3),
            }
        )

    tp = len(matched_pairs)
    fp = len(predicted) - tp
    fn = len(ground_truth) - tp
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "matched_pairs": matched_pairs,
    }


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute Precision, Recall, and F1 safely."""
    if tp == 0 and fp == 0 and fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_cohens_kappa(
    rater_a: Sequence[int | str],
    rater_b: Sequence[int | str],
) -> float:
    """Compute Cohen's kappa inter-rater agreement between two aligned label sequences."""
    if len(rater_a) != len(rater_b):
        raise ValueError("Rater sequences must have equal length.")
    n = len(rater_a)
    if n == 0:
        return 0.0

    labels = sorted(set(rater_a) | set(rater_b))
    po = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / float(n)
    pe = sum(
        (sum(1 for a in rater_a if a == lbl) / float(n))
        * (sum(1 for b in rater_b if b == lbl) / float(n))
        for lbl in labels
    )
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def score_actionability(issue: UsabilityIssue) -> int:
    """Score a single UsabilityIssue on a deterministic 1-5 actionability rubric."""
    score = 1  # Base point for valid schema claim + recommendation

    # +1: Concrete numeric/factual measurement in evidence
    if issue.evidence_metrics or bool(re.search(r"\d", issue.evidence)):
        score += 1

    # +1: Concrete actionable recommendation with specific verb and sufficient detail
    rec_lower = issue.recommendation.lower()
    if len(issue.recommendation.strip()) >= 40 and any(v in rec_lower for v in ACTIONABLE_VERBS):
        score += 1

    # +1: Target localization via bbox or element_ids
    if issue.bbox is not None or len(issue.element_ids) > 0:
        score += 1

    # +1: Explicit epistemic clarity (verified/measured status or limitation note when uncertain)
    if (not issue.is_possible_issue and issue.verification_status in {"verified_by_dom", "measured_from_pixels", "heuristic_rule_match"}) or (
        issue.is_possible_issue and bool(issue.limitation_note)
    ):
        score += 1

    return min(5, max(1, score))


def compute_actionability_stats(issues: list[UsabilityIssue]) -> dict[str, float]:
    """Compute 1-5 actionability rubric summary statistics across a list of issues."""
    if not issues:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    scores = [score_actionability(i) for i in issues]
    return {
        "count": len(scores),
        "mean": round(float(statistics.mean(scores)), 3),
        "median": round(float(statistics.median(scores)), 3),
        "min": float(min(scores)),
        "max": float(max(scores)),
    }


def compute_reproducibility(run_results: list[list[UsabilityIssue]]) -> dict[str, float]:
    """Measure consistency across repeated runs via pairwise Jaccard similarity and count std dev."""
    if len(run_results) < 2:
        return {
            "runs": len(run_results),
            "mean_pairwise_jaccard": 1.0,
            "exact_match_rate": 1.0,
            "count_std": 0.0,
        }

    sets = [
        {(issue.category, issue.severity, issue.bbox) for issue in run}
        for run in run_results
    ]
    jaccards: list[float] = []
    exact_matches = 0
    total_pairs = 0

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            total_pairs += 1
            union = sets[i] | sets[j]
            inter = sets[i] & sets[j]
            jac = 1.0 if not union else len(inter) / float(len(union))
            jaccards.append(jac)
            if sets[i] == sets[j]:
                exact_matches += 1

    counts = [len(r) for r in run_results]
    count_std = statistics.pstdev(counts) if len(counts) > 1 else 0.0
    return {
        "runs": len(run_results),
        "mean_pairwise_jaccard": round(float(statistics.mean(jaccards)), 4),
        "exact_match_rate": round(exact_matches / float(max(1, total_pairs)), 4),
        "count_std": round(float(count_std), 4),
    }


def evaluate_predictions_against_ground_truth(
    predictions_by_example: dict[str, list[UsabilityIssue]],
    ground_truth_data: dict[str, Any],
    iou_threshold: float = 0.20,
    reproducibility_runs: dict[str, list[list[UsabilityIssue]]] | None = None,
) -> dict[str, Any]:
    """Evaluate a mapping of example_id -> predicted issues against ground_truth.json data."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    per_example: dict[str, Any] = {}
    all_pred_issues: list[UsabilityIssue] = []

    # Build binary presence vectors per (example, category) for Cohen's kappa
    gt_binary: list[int] = []
    pred_binary: list[int] = []

    for ex in ground_truth_data.get("examples", []):
        ex_id = ex["id"]
        gt_issues = ex.get("issues", [])
        pred_issues = predictions_by_example.get(ex_id, [])
        all_pred_issues.extend(pred_issues)

        match = match_issues(pred_issues, gt_issues, iou_threshold=iou_threshold)
        prf = compute_precision_recall_f1(
            match["true_positives"],
            match["false_positives"],
            match["false_negatives"],
        )
        total_tp += match["true_positives"]
        total_fp += match["false_positives"]
        total_fn += match["false_negatives"]

        gt_cats = {g["category"] for g in gt_issues}
        pred_cats = {p.category for p in pred_issues}
        for cat in ISSUE_CATEGORIES:
            gt_binary.append(1 if cat in gt_cats else 0)
            pred_binary.append(1 if cat in pred_cats else 0)

        per_example[ex_id] = {
            **match,
            **prf,
            "predicted_count": len(pred_issues),
            "ground_truth_count": len(gt_issues),
        }

    overall = compute_precision_recall_f1(total_tp, total_fp, total_fn)
    kappa = compute_cohens_kappa(gt_binary, pred_binary)
    actionability = compute_actionability_stats(all_pred_issues)

    repro_summary: dict[str, float] = {
        "runs": 1,
        "mean_pairwise_jaccard": 1.0,
        "exact_match_rate": 1.0,
        "count_std": 0.0,
    }
    if reproducibility_runs:
        per_ex_repro = [
            compute_reproducibility(runs)
            for runs in reproducibility_runs.values()
            if len(runs) >= 2
        ]
        if per_ex_repro:
            repro_summary = {
                "runs": int(per_ex_repro[0]["runs"]),
                "mean_pairwise_jaccard": round(
                    float(statistics.mean(r["mean_pairwise_jaccard"] for r in per_ex_repro)), 4
                ),
                "exact_match_rate": round(
                    float(statistics.mean(r["exact_match_rate"] for r in per_ex_repro)), 4
                ),
                "count_std": round(
                    float(statistics.mean(r["count_std"] for r in per_ex_repro)), 4
                ),
            }

    return {
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        **overall,
        "cohens_kappa": kappa,
        "actionability": actionability,
        "reproducibility": repro_summary,
        "per_example": per_example,
    }


def evaluate_dataset(
    ground_truth_path: str = "data/examples/ground_truth.json",
    use_urls: bool = False,
    repeats: int = 2,
    iou_threshold: float = 0.20,
) -> dict[str, Any]:
    """Run the multi-agent evaluator across the entire ground-truth dataset and compute all metrics."""
    gt_file = Path(ground_truth_path)
    gt_data = json.loads(gt_file.read_text(encoding="utf-8"))

    predictions_by_example: dict[str, list[UsabilityIssue]] = {}
    repro_runs: dict[str, list[list[UsabilityIssue]]] = {}

    for ex in gt_data.get("examples", []):
        ex_id = ex["id"]
        img_path = ex["image_path"]
        url = Path(ex["html_path"]).resolve().as_uri() if (use_urls and ex.get("html_path")) else None

        runs_for_ex: list[list[UsabilityIssue]] = []
        for r in range(max(1, repeats)):
            state = run_usability_evaluation(
                image_path=img_path,
                url=url,
                run_id=f"eval-{ex_id}-r{r + 1}",
            )
            runs_for_ex.append(state["validated_findings"])

        predictions_by_example[ex_id] = runs_for_ex[0]
        repro_runs[ex_id] = runs_for_ex

    return evaluate_predictions_against_ground_truth(
        predictions_by_example=predictions_by_example,
        ground_truth_data=gt_data,
        iou_threshold=iou_threshold,
        reproducibility_runs=repro_runs,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Usability Evaluator against ground_truth.json.")
    parser.add_argument("--ground-truth", default="data/examples/ground_truth.json")
    parser.add_argument("--use-urls", action="store_true", default=False)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--iou-threshold", type=float, default=0.20)
    parser.add_argument("--compare-baseline", action="store_true", default=False)
    args = parser.parse_args(argv)

    results = evaluate_dataset(
        ground_truth_path=args.ground_truth,
        use_urls=args.use_urls,
        repeats=args.repeats,
        iou_threshold=args.iou_threshold,
    )

    print("\n=== Multi-Agent Usability Evaluator Benchmark ===")
    print(f"Dataset        : {args.ground_truth} ({len(results['per_example'])} examples)")
    print(f"Mode           : {'Screenshot + Playwright DOM' if args.use_urls else 'Screenshot-only'}")
    print(
        f"Counts         : TP={results['true_positives']}, "
        f"FP={results['false_positives']}, FN={results['false_negatives']}"
    )
    print(f"Precision      : {results['precision']:.4f}")
    print(f"Recall         : {results['recall']:.4f}")
    print(f"F1 Score       : {results['f1']:.4f}")
    print(f"Cohen's kappa  : {results['cohens_kappa']:.4f}")
    print(
        f"Actionability  : mean={results['actionability']['mean']:.2f}/5.00 "
        f"(median={results['actionability']['median']:.2f}, n={results['actionability']['count']})"
    )
    print(
        f"Reproducibility: Jaccard={results['reproducibility']['mean_pairwise_jaccard']:.4f}, "
        f"exact_match={results['reproducibility']['exact_match_rate']:.4f} "
        f"(repeats={results['reproducibility']['runs']})"
    )
    print("\nPer-Example Breakdown:")
    for ex_id, stats in results["per_example"].items():
        print(
            f"  - {ex_id:24s}: P={stats['precision']:.2f} R={stats['recall']:.2f} "
            f"F1={stats['f1']:.2f} (pred={stats['predicted_count']}, gt={stats['ground_truth_count']})"
        )

    if args.compare_baseline:
        from evaluation.baseline_vlm import compare_agentic_vs_baseline

        comp = compare_agentic_vs_baseline(args.ground_truth)
        print("\n=== Single-VLM Baseline Comparison ===")
        print(
            f"Agentic  -> P={comp['agentic']['precision']:.4f}, R={comp['agentic']['recall']:.4f}, "
            f"F1={comp['agentic']['f1']:.4f}, Actionability={comp['agentic']['actionability']['mean']:.2f}/5"
        )
        print(
            f"Baseline -> P={comp['baseline_vlm']['precision']:.4f}, R={comp['baseline_vlm']['recall']:.4f}, "
            f"F1={comp['baseline_vlm']['f1']:.4f}, Actionability={comp['baseline_vlm']['actionability']['mean']:.2f}/5"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
