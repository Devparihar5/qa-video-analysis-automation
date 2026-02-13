# QA Video Analysis Automation

A multimodal, agent-driven system for validating Hercules test runs against planned steps, video evidence, and final test output signals.

## Overview

This project analyzes product videos (for example, checkout or onboarding flows) and determines whether each planned step was completed as expected.

Instead of relying on OCR-heavy pipelines, it extracts event frames from the video and sends those frames directly to a multimodal LLM for contextual interpretation.

## Key Capabilities

- **Event-based frame extraction** to capture meaningful UI transitions.
- **Multimodal visual reasoning** (no OCR dependency) for interface-level understanding.
- **Multi-agent validation flow** that separates video evidence checks, test-result consistency checks, and final arbitration.
- **Structured reporting** in CSV and JSON formats for auditability.
- **Streamlit interface** for interactive analysis with sample inputs or uploaded files.

## Architecture

```mermaid
flowchart TD
    A[Planning Log JSON] --> B[Step Parser]
    C[Test Result XML] --> D[Test Result Parser]
    E[Recorded Video] --> F[Event Frame Extractor]

    B --> G[StepAgent Context]
    D --> H[TestAgent]
    F --> I[VideoWalkthroughAgent]

    G --> I
    I --> J[JudgeAgent]
    H --> J

    J --> K[Deviation Report JSON]
    J --> L[Deviation Report CSV]
    J --> M[Streamlit Dashboard]
```

## Processing Pipeline

1. **Parse planning log** to get ordered expected steps.
2. **Parse test-result XML** for execution and assertion context.
3. **Extract event frames** from one or more input videos using UI-change detection.
4. **Run multi-agent analysis**:
   - `VideoWalkthroughAgent` validates each step against visual evidence.
   - `TestAgent` checks consistency with test-result signals.
   - `JudgeAgent` decides final status (`ok` or `deviation`) with rationale.
5. **Generate reports** for downstream review and governance.

## Repository Structure

```text
.
├─ README.md
├─ requirements.txt
├─ .env.example
├─ streamlit_app.py
├─ sample_data/
│  ├─ sample_planning_log.json
│  ├─ sample_test_result.xml
│  └─ sample_video.mp4
└─ src/
   ├─ __init__.py
   ├─ agents.py
   ├─ main.py
   ├─ models.py
   ├─ parsers.py
   ├─ report.py
   └─ video_events.py
```

## Prerequisites

- Python 3.9+
- A Google Gemini API key with access to a multimodal model

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env` and set:

- `GEMINI_API_KEY` (required)
- `GEMINI_MODEL` (optional, default: `gemini-2.0-flash`)
- `GEMINI_TEMPERATURE` (optional, default: `1.0`)

## Usage

### 1) Streamlit UI (recommended)

```bash
streamlit run streamlit_app.py
```

Open: `http://localhost:8501`

### 2) Command-line execution

```bash
python -m src.main
```

## Input Data

Provide three artifacts:

1. **Planning log** (`.json`) with expected step sequence.
2. **Execution video(s)** (`.mp4` / `.webm`) of the real run.
3. **Final test output** (`.xml`) containing execution outcomes.

Sample files are available in `sample_data/` for quick validation.

## Outputs

After a run, the system generates:

- `deviation_report.csv` — tabular summary with `Step`, `Description`, `Result`, and `Notes`.
- `deviation_report.json` — detailed reasoning, including agent decisions.

If all claimed steps are validated, the summary includes: `No deviations detected.`

## Notes

- Event extraction and multimodal interpretation quality can vary based on video clarity and frame rate.
- Use consistent recording settings and stable UI animations for best results.
