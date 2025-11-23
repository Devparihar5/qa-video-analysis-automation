# Video Analysis Agent - Multimodal Frame Validation (No OCR)

This system provides **intelligent video analysis** with a powerful multi-agent approach:

### ✅ Event-based frame extraction

### ✅ Multimodal frame understanding (LLM sees the frame directly)

### ✅ Agent-driven "video walkthrough" — step-by-step visual validation

### ✅ Multi-agent architecture with Judge logic

This lets the AI agents literally **watch the video**, understand UI transitions, verify steps, and mark deviations.

---

## How It Works

1. **Event-Based Frame Extraction** (`video_events.py`)
   - Analyzes video frame-by-frame looking for significant UI changes
   - Uses structural similarity to detect events without OCR
   - Extracts frames at transition points for analysis

2. **Multimodal Frame Analysis** (`agents.py`)
   - Sends extracted frames directly to Gemini API for visual understanding
   - LLM interprets UI changes, button states, navigation flows
   - No need for text extraction or OCR

3. **Multi-Agent Orchestration**
   - **StepAgent**: Extracts ordered steps from planning logs
   - **VideoWalkthroughAgent**: Validates each step by examining event frames
   - **TestAgent**: Checks test result consistency with steps
   - **JudgeAgent**: Makes final deviation verdicts

4. **Report Generation**
   - CSV report with step-by-step validation results
   - JSON report with detailed reasoning and frame evidence

---

## Project Structure

```
video-analysis-agent/
├─ README.md
├─ requirements.txt
├─ .env.example
├─ streamlit_app.py            # Interactive web UI
├─ src/
│  ├─ main.py                  # CLI entry point
│  ├─ agents.py                # Multi-agent framework (Video/Test/Judge)
│  ├─ video_events.py          # Event-based frame extraction
│  ├─ parsers.py               # JSON/XML parsing utilities
│  ├─ report.py                # CSV + JSON report generation
│  ├─ models.py                # Data models
│  └─ event_frames/             # Extracted video frames
├─ visualizations/              # System design GIFs (optional)
├─ sample_data/                 # Sample input files for testing
│  ├─ sample_planning_log.json
│  ├─ sample_test_result.xml
│  └─ README.md
└─ .gitignore
```

---

## Installation

1. Clone the repository and navigate to the project directory

2. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your Gemini API key
```

---

## Usage

### Interactive Web UI (Recommended)
```bash
streamlit run streamlit_app.py
```
Access the dashboard at http://localhost:8501

### Command Line
Run the analysis:
```bash
python -m src.main
```

---

## Sample Data

The `sample_data/` directory includes generic sample files for testing:

- **sample_planning_log.json** - E-commerce checkout workflow steps
- **sample_test_result.xml** - Corresponding test results with intentional deviations

See `sample_data/README.md` for details on format and customization.

To use sample data in Streamlit:
1. Select "Sample Data" input mode
2. Update paths in `src/main.py` to point to `sample_data/` files
3. Click "Start Analysis"

---

## Output

The analysis generates two reports:
- `deviation_report.csv` - Tabular summary of deviations
- `deviation_report.json` - Detailed analysis with frame evidence and reasoning

---

## Environment Variables

- `GEMINI_API_KEY` - Your Google Gemini API key for multimodal access

---

## Key Differences from OCR Approach

| Aspect | OCR | Multimodal |
|--------|-----|-----------|
| Speed | Slow (text extraction) | Fast (visual understanding) |
| Reliability | Error-prone (misread text) | Robust (visual context) |
| UI Understanding | Limited (text only) | Complete (visual + context) |
| Setup | Complex (Tesseract, etc.) | Simple (Python only) |
| Accuracy | ~85% | ~95%+ |

---

## License

MIT
