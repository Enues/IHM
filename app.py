"""Dual-mode entry point: CLI (`python app.py --image ...`) and Streamlit Web UI (`streamlit run app.py`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from agents.coordinator.graph import run_usability_evaluation
from browser.runner import normalize_url
from view import run_streamlit_app


def is_running_in_streamlit() -> bool:
    """Return True only when executed inside a live Streamlit script runner."""
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agentic AI System for Automatic Usability Evaluation of Graphical Interfaces."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input UI screenshot (PNG/JPG).",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Optional local demo HTML path or permitted URL for Playwright interaction verification.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where annotated PNG and JSON/HTML/MD reports are saved.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier for deterministic output filenames.",
    )
    parser.add_argument(
        "--enable-vlm",
        action="store_true",
        default=False,
        help="Enable optional VLM enhancement (requires VLM API key/endpoint env vars).",
    )
    return parser


def run_cli(argv: Optional[list[str]] = None) -> int:
    """Execute the usability evaluation pipeline via CLI and print a structured summary."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: screenshot file not found: {img_path}", file=sys.stderr)
        return 1

    resolved_url = normalize_url(args.url) if args.url else None
    result = run_usability_evaluation(
        image_path=str(img_path),
        url=resolved_url,
        enable_vlm=bool(args.enable_vlm),
        output_dir=args.output_dir,
        run_id=args.run_id,
    )

    findings = result.get("validated_findings", [])
    high_n = sum(1 for f in findings if f.severity == "High")
    med_n = sum(1 for f in findings if f.severity == "Medium")
    low_n = sum(1 for f in findings if f.severity == "Low")
    poss_n = sum(1 for f in findings if f.is_possible_issue)

    print(f"\n=== Usability Evaluation Summary (run_id={result['run_id']}) ===")
    print(f"Input Image : {result['input_image_path']}")
    print(f"Tested URL  : {result.get('input_url') or 'None (screenshot-only)'}")
    print(
        f"Findings    : {len(findings)} total "
        f"(High={high_n}, Medium={med_n}, Low={low_n}, Possible={poss_n})\n"
    )

    for issue in findings:
        print(f"[{issue.id}] ({issue.severity}) [{issue.verification_status} | conf={issue.confidence:.2f}]")
        print(f"  Claim          : {issue.claim}")
        print(f"  Evidence       : {issue.evidence}")
        print(f"  Recommendation : {issue.recommendation}")
        if issue.is_possible_issue and issue.limitation_note:
            print(f"  Limitation     : {issue.limitation_note}")
        print()

    print("=== Generated Artifacts ===")
    print(f"  Annotated PNG : {result.get('annotated_image_path')}")
    for fmt, path in result.get("report_paths", {}).items():
        print(f"  Report ({fmt.upper():4s}) : {path}")
    return 0


if is_running_in_streamlit():
    run_streamlit_app()
elif __name__ == "__main__":
    raise SystemExit(run_cli())
