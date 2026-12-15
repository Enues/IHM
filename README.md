# Agentic AI System for Automatic Usability Evaluation of Graphical Interfaces

A modular, deterministic-first multi-agent Python application that inspects screenshots of web/mobile graphical interfaces (and optionally live local/demo URLs) to detect, verify, annotate, and report actionable usability and accessibility issues.

- **Core Research Question:** *Does a coordinated agentic evaluator identify more reproducible and actionable usability problems than a single Vision-Language Model (VLM)?*
- **Outputs:** Canonical JSON report (source of truth), styled standalone HTML report, Markdown report, and Pillow-annotated evidence screenshots with color-coded bounding boxes and issue IDs.

---

## System Architecture

```mermaid
flowchart TD
    IN["Input Screenshot (+ Optional Permitted URL)"] --> P["Interface Perception Agent (OpenCV + Tesseract OCR)"]
    P --> L["Layout Analysis Agent (Geometry & Button Consistency)"]
    L --> A["Accessibility Agent (WCAG Pixel Contrast & Target Size)"]
    A --> H["Heuristic Evaluation Agent (Nielsen Rules)"]
    H --> R{"Coordinator Router (URL provided?)"}
    R -- "Yes (Permitted URL)" --> I["Interaction Simulation Agent (Playwright DOM & Submit Probe)"]
    R -- "No (Screenshot Only)" --> V["Optional VLM Hook (Disabled by Default)"]
    I --> V
    V --> REC["Recommendation Agent (Actionable Fixes & Severity)"]
    REC --> VAL["Validation Agent (Schema, Deduplication & Epistemic Humility)"]
    VAL --> REP["Annotator (Pillow) & Report Renderers (JSON / HTML / MD)"]
```

---

## Agent Inputs & Outputs

| Component | Module | State Inputs | State Outputs | Deterministic Tools Used |
| :--- | :--- | :--- | :--- | :--- |
| **Interface Perception Agent** | `agents/perception.py` | `input_image_path` | `detected_elements` | OpenCV contours/color/corner radius, `pytesseract` OCR |
| **Layout Analysis Agent** | `agents/layout.py` | `detected_elements`, `raw_findings` | Appends layout findings to `raw_findings` | `checks/geometry.py`, `checks/style_consistency.py` |
| **Accessibility Agent** | `agents/accessibility.py` | `input_image_path`, `detected_elements`, `raw_findings` | Appends contrast & target-size findings to `raw_findings` | `checks/contrast.py`, `checks/geometry.py` |
| **Heuristic Evaluation Agent** | `agents/heuristic.py` | `detected_elements`, `raw_findings` | Appends Nielsen heuristic findings to `raw_findings` | `checks/heuristics.py` |
| **Interaction Simulation Agent** | `agents/interaction.py` | `input_url`, `raw_findings` | `browser_evidence`, appends `verified_by_dom` findings | Playwright Chromium via `browser/runner.py` |
| **Recommendation Agent** | `agents/recommendation.py` | `raw_findings` | Enriched `raw_findings` (concrete fixes, normalized severity) | Category remediation playbook & severity rubric |
| **Validation Agent** | `agents/validation.py` | `raw_findings`, `browser_evidence` | Deduplicated, sorted `validated_findings` (`U-01`..`U-NN`) | Pydantic strict validation, IoU deduplication, Epistemic Humility audit |
| **LangGraph Coordinator** | `agents/graph.py` | `EvaluatorState` | Full `EvaluatorState`, `annotated_image_path`, `report_paths` | `langgraph.graph.StateGraph`, `reports/annotator.py`, `reports/renderer.py` |

---

## Core Design Rules

1. **Strict Issue Schema (`state.py`):** Every reported `UsabilityIssue` enforces non-empty `id`, `category`, `claim`, `evidence`, `severity` (`High` | `Medium` | `Low`), `recommendation`, `confidence` (`0.0–1.0`), and `verification_status` (`verified_by_dom`, `measured_from_pixels`, `heuristic_rule_match`, `vlm_assisted_needs_human_review`, or `possible_issue_needs_human_review`).
2. **Epistemic Humility:** Whenever screenshot-only evidence cannot verify dynamic behavior (e.g., whether inline validation appears after clicking Submit) or pixel sampling on anti-aliased text is uncertain, findings are explicitly marked `is_possible_issue=True` with a mandatory `limitation_note`. When Playwright DOM verification confirms the same finding, the Validation Agent upgrades it to `verified_by_dom`.
3. **Deterministic First, VLM Optional:** All core inspection, annotation, reporting, and test workflows run offline with zero API keys and deterministic reproducibility.

---

## Installation (OS-Agnostic)

### 1. Create and Activate a Python 3.11+ Virtual Environment

- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```

### 2. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install Tesseract OCR

- **Ubuntu / Debian:** `sudo apt-get install tesseract-ocr`
- **Arch Linux:** `sudo pacman -S tesseract tesseract-data-eng`
- **macOS (Homebrew):** `brew install tesseract`
- **Windows:** Install from UB Mannheim Tesseract builds and add to `PATH`.

Verify with `tesseract --version`. (If system `eng.traineddata` is absent, placing `eng.traineddata` in `data/tessdata/` is auto-detected.)

### 4. Install Playwright Chromium

```bash
playwright install chromium
```

---

## Usage

### 1. CLI Mode

Screenshot-only evaluation on the canonical University Portal demo:
```bash
python app.py --image data/examples/university_reg.png --output-dir outputs
```

Screenshot + Playwright live DOM & empty-submit verification:
```bash
python app.py \
  --image data/examples/university_reg.png \
  --url browser/demo_pages/university_reg.html \
  --output-dir outputs
```

### 2. Streamlit Web UI

```bash
streamlit run app.py
```
Upload any UI screenshot or choose from the 5 built-in demo examples, optionally attach a local demo/permitted URL, inspect side-by-side original vs. annotated evidence screenshots, filter issues by severity, and download JSON, HTML, Markdown, and PNG reports.

### 3. Optional VLM Enhancement & Single-VLM Baseline

Set environment variables to enable live VLM providers (`openai`, `gemini`, or `openai_compatible`):
```bash
export VLM_PROVIDER=openai
export OPENAI_API_KEY=...
python app.py --image data/examples/university_reg.png --enable-vlm --output-dir outputs
```

### 4. Research Evaluation & Baseline Comparison

Evaluate across all 5 ground-truth examples (`data/examples/ground_truth.json`), computing Precision, Recall, F1, Cohen's $\kappa$, Actionability (1–5), and Reproducibility:
```bash
python -m evaluation.metrics --repeats 2 --compare-baseline
```

### 5. Automated Test Suite

```bash
pytest -v
```

---

## Limitations & Responsible Use

- **Static Screenshot Limits:** Screenshot-only evaluation cannot observe runtime DOM state, keyboard focus rings, screen-reader announcements, or post-submit error handling. Such findings are intentionally flagged as `"Possible issue"` with explicit limitation notes rather than asserted as confirmed failures.
- **OCR & Pixel Contrast Variance:** Anti-aliased fonts, decorative icons, or stylized backgrounds can introduce slight variance in OCR text recognition and pixel-sampled WCAG contrast ratios; attach a local HTML/staging URL when exact computed CSS and DOM attributes are required.
- **URL Safety Boundary:** Playwright automation in `browser/runner.py` is restricted by default to local HTML files (`file://`), `localhost`/`127.0.0.1`, or hosts explicitly allowlisted via `USABILITY_ALLOWED_HOSTS`. Do not point automated interaction testing at third-party websites without authorization.
