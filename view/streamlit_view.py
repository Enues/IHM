"""Streamlit web view for the Agentic Usability Evaluator."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from agents.coordinator.graph import run_usability_evaluation
from browser.runner import normalize_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_streamlit_app() -> None:
    """Render the interactive Streamlit usability evaluation dashboard."""
    import streamlit as st

    st.set_page_config(page_title="Agentic Usability Evaluator", layout="wide")
    st.title("Agentic AI Usability Evaluator")
    st.caption(
        "Deterministic-first multi-agent interface inspection powered by OpenCV, Tesseract OCR, "
        "Playwright DOM simulation, Pillow annotation, and LangGraph."
    )

    examples_dir = PROJECT_ROOT / "data" / "examples"
    demo_images = sorted(examples_dir.glob("*.png")) if examples_dir.exists() else []

    with st.sidebar:
        st.header("Evaluation Input")
        input_mode = st.radio(
            "Screenshot Source",
            options=["Use Built-in Demo", "Upload Screenshot"],
            index=0 if demo_images else 1,
        )

        selected_image_path: Optional[Path] = None
        default_demo_url: str = ""

        if input_mode == "Use Built-in Demo" and demo_images:
            demo_names = [p.name for p in demo_images]
            default_idx = (
                demo_names.index("university_reg.png")
                if "university_reg.png" in demo_names
                else 0
            )
            chosen_name = st.selectbox("Demo Screenshot", demo_names, index=default_idx)
            selected_image_path = examples_dir / chosen_name
            matching_html = PROJECT_ROOT / "browser" / "demo_pages" / f"{selected_image_path.stem}.html"
            if matching_html.exists():
                attach_demo_dom = st.checkbox(
                    f"Attach matching local demo HTML ({matching_html.name}) for Playwright DOM verification",
                    value=True,
                )
                if attach_demo_dom:
                    default_demo_url = matching_html.resolve().as_uri()
        else:
            uploaded = st.file_uploader("Upload UI Screenshot", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                tmp_dir = Path(tempfile.mkdtemp(prefix="usability_upload_"))
                selected_image_path = tmp_dir / uploaded.name
                selected_image_path.write_bytes(uploaded.getvalue())

        url_input = st.text_input(
            "Optional Permitted URL / Local HTML Path",
            value=default_demo_url,
            help=(
                "Playwright interaction simulation is restricted to local demo pages (file://), "
                "localhost/127.0.0.1, or hosts listed in USABILITY_ALLOWED_HOSTS."
            ),
        )
        enable_vlm = st.checkbox(
            "Enable Optional VLM Enhancement (requires API key env var)",
            value=False,
        )
        run_btn = st.button("Run Usability Evaluation", type="primary", use_container_width=True)

    if run_btn:
        if selected_image_path is None or not selected_image_path.exists():
            st.error("Please select a built-in demo or upload a screenshot before running.")
            return

        out_dir = Path(tempfile.mkdtemp(prefix="usability_report_"))
        with st.spinner("Running LangGraph multi-agent usability evaluation..."):
            result = run_usability_evaluation(
                image_path=str(selected_image_path),
                url=normalize_url(url_input) if url_input.strip() else None,
                enable_vlm=enable_vlm,
                output_dir=str(out_dir),
            )
        st.session_state["last_eval_result"] = result

    result = st.session_state.get("last_eval_result")
    if not result:
        st.info("Configure an input screenshot in the sidebar and click **Run Usability Evaluation**.")
        return

    findings = result.get("validated_findings", [])
    high_n = sum(1 for f in findings if f.severity == "High")
    med_n = sum(1 for f in findings if f.severity == "Medium")
    low_n = sum(1 for f in findings if f.severity == "Low")
    poss_n = sum(1 for f in findings if f.is_possible_issue)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Findings", len(findings))
    c2.metric("High Severity", high_n)
    c3.metric("Medium Severity", med_n)
    c4.metric("Low Severity", low_n)
    c5.metric("Possible Issues", poss_n)

    st.subheader("Visual Evidence")
    col_orig, col_anno = st.columns(2)
    with col_orig:
        st.image(result["input_image_path"], caption="Original Screenshot", use_container_width=True)
    with col_anno:
        if result.get("annotated_image_path") and Path(result["annotated_image_path"]).exists():
            st.image(
                result["annotated_image_path"],
                caption="Annotated Evidence Screenshot",
                use_container_width=True,
            )

    st.subheader("Validated Usability Findings")
    f_col1, f_col2 = st.columns([2, 1])
    with f_col1:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with f_col2:
        only_possible = st.checkbox("Show only possible issues", value=False)

    filtered = [
        f
        for f in findings
        if f.severity in sev_filter and (not only_possible or f.is_possible_issue)
    ]

    if not filtered:
        st.success("No findings match the current filter criteria.")
    else:
        for issue in filtered:
            title = f"{issue.id} | [{issue.severity}] | {issue.claim}"
            with st.expander(title, expanded=(issue.severity == "High")):
                st.markdown(f"**Category:** `{issue.category}`")
                st.markdown(f"**Measured Evidence:** {issue.evidence}")
                st.markdown(f"**Recommendation:** {issue.recommendation}")
                st.markdown(
                    f"**Confidence / Verification:** `{issue.confidence:.2f}` — `{issue.verification_status}` "
                    f"| **Source Agent(s):** `{issue.source_agent}`"
                )
                if issue.bbox:
                    st.markdown(f"**Bounding Box:** `{list(issue.bbox)}`")
                if issue.is_possible_issue and issue.limitation_note:
                    st.warning(f"**Epistemic Humility / Limitation:** {issue.limitation_note}")

    if result.get("browser_evidence"):
        with st.expander("Browser DOM & Interaction Evidence", expanded=False):
            st.json(result["browser_evidence"])

    st.subheader("Download Reports & Evidence")
    dl1, dl2, dl3, dl4 = st.columns(4)
    report_paths = result.get("report_paths", {})
    if report_paths.get("json") and Path(report_paths["json"]).exists():
        dl1.download_button(
            "Download JSON Report",
            data=Path(report_paths["json"]).read_bytes(),
            file_name=Path(report_paths["json"]).name,
            mime="application/json",
            use_container_width=True,
        )
    if report_paths.get("html") and Path(report_paths["html"]).exists():
        dl2.download_button(
            "Download HTML Report",
            data=Path(report_paths["html"]).read_bytes(),
            file_name=Path(report_paths["html"]).name,
            mime="text/html",
            use_container_width=True,
        )
    if report_paths.get("md") and Path(report_paths["md"]).exists():
        dl3.download_button(
            "Download Markdown Report",
            data=Path(report_paths["md"]).read_bytes(),
            file_name=Path(report_paths["md"]).name,
            mime="text/markdown",
            use_container_width=True,
        )
    if result.get("annotated_image_path") and Path(result["annotated_image_path"]).exists():
        dl4.download_button(
            "Download Annotated PNG",
            data=Path(result["annotated_image_path"]).read_bytes(),
            file_name=Path(result["annotated_image_path"]).name,
            mime="image/png",
            use_container_width=True,
        )
