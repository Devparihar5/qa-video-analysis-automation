"""
Streamlit UI for Video Analysis
"""
import streamlit as st
import os
import json
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, os.path.dirname(__file__))

from src.parsers import parse_planning_log, parse_test_result_xml
from src.video_events import extract_event_frames_from_videos
from src.agents import VideoWalkthroughAgent, TestAgent, JudgeAgent
from src.report import write_report, generate_summary

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Video Analysis",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .ok-badge {
        background-color: #10b981;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .deviation-badge {
        background-color: #ef4444;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-weight: bold;
    }
    .pending-badge {
        background-color: #f59e0b;
        color: white;
        padding: 5px 10px;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_started' not in st.session_state:
    st.session_state.analysis_started = False
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'results' not in st.session_state:
    st.session_state.results = None
if 'summary' not in st.session_state:
    st.session_state.summary = None
if 'current_step' not in st.session_state:
    st.session_state.current_step = 0
if 'input_mode' not in st.session_state:
    st.session_state.input_mode = None
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = {}

def get_badge_html(status):
    """Get HTML badge for status"""
    if status == "ok":
        return '<span class="ok-badge">✓ OK</span>'
    elif status == "deviation":
        return '<span class="deviation-badge">✗ Deviation</span>'
    else:
        return '<span class="pending-badge">⏳ Pending</span>'

def validate_inputs(mode='sample'):
    """Validate that all required input files exist"""
    if mode == 'sample':
        BASE = os.path.dirname(__file__)
        inputs = os.path.join(BASE, "sample_data")
        
        planning_log = os.path.join(inputs, "sample_planning_log.json")
        video_paths = [os.path.join(inputs, "sample_video.mp4")]
        xml = os.path.join(inputs, "sample_test_result.xml")
        
        errors = []
        if not os.path.exists(planning_log):
            errors.append(f"Planning log not found: {planning_log}")
        for video in video_paths:
            if not os.path.exists(video):
                errors.append(f"Video not found: {video}")
        if not os.path.exists(xml):
            errors.append(f"Test result XML not found: {xml}")
        
        return errors
    
    elif mode == 'upload':
        errors = []
        uploaded = st.session_state.uploaded_files
        
        if not uploaded.get('planning_log'):
            errors.append("Planning log (JSON) not uploaded")
        if not uploaded.get('videos'):
            errors.append("At least one video file not uploaded")
        if not uploaded.get('test_xml'):
            errors.append("Test result (XML) not uploaded")
        
        return errors
    
    return []

def run_analysis(mode='sample'):
    """Execute the analysis pipeline"""
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    
    if not GEMINI_API_KEY:
        st.error("❌ GEMINI_API_KEY not set in environment variables")
        return None
    
    import tempfile
    
    # Setup paths based on mode
    BASE = os.path.dirname(__file__)
    event_frames_dir = os.path.join(BASE, "src/event_frames")
    
    if mode == 'sample':
        inputs = os.path.join(BASE, "sample_data")
        planning_log = os.path.join(inputs, "sample_planning_log.json")
        video_paths = [os.path.join(inputs, "sample_video.mp4")]
        xml = os.path.join(inputs, "sample_test_result.xml")
    else:  # upload mode
        # Create temp directory for uploaded files
        temp_dir = tempfile.mkdtemp()
        
        # Save uploaded files
        planning_log = os.path.join(temp_dir, "agent_inner_logs.json")
        xml = os.path.join(temp_dir, "test_result.xml")

        with open(planning_log, 'wb') as f:
            f.write(st.session_state.uploaded_files['planning_log'].getbuffer())

        video_paths = []
        for idx, video_upload in enumerate(st.session_state.uploaded_files['videos'], start=1):
            video_path = os.path.join(temp_dir, f"video_{idx}.webm")
            with open(video_path, 'wb') as f:
                f.write(video_upload.getbuffer())
            video_paths.append(video_path)

        with open(xml, 'wb') as f:
            f.write(st.session_state.uploaded_files['test_xml'].getbuffer())
    
    llm_cfg = {
        "api_key": GEMINI_API_KEY,
        "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        "temperature": float(os.getenv("GEMINI_TEMPERATURE", 1.0))
    }
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_placeholder = st.empty()
    
    # Step 1: Parse planning log
    status_placeholder.info("📋 Step 1/5: Parsing planning log...")
    progress_bar.progress(20)
    steps = parse_planning_log(planning_log)
    st.success(f"✓ Found {len(steps)} steps")
    
    # Step 2: Parse test result
    status_placeholder.info("📋 Step 2/5: Parsing test result...")
    progress_bar.progress(40)
    test_result = parse_test_result_xml(xml)
    st.success("✓ Test result parsed")
    
    # Step 3: Extract event frames
    status_placeholder.info("🎬 Step 3/5: Extracting event frames from video evidence...")
    progress_bar.progress(60)
    events = extract_event_frames_from_videos(video_paths, event_frames_dir)
    st.success(f"✓ Extracted {len(events)} frames from {len(video_paths)} video(s)")
    
    # Step 4: Run analysis
    status_placeholder.info("🤖 Step 4/5: Running multi-agent analysis...")
    progress_bar.progress(80)
    
    video_agent = VideoWalkthroughAgent(llm_cfg)
    test_agent = TestAgent(llm_cfg)
    judge = JudgeAgent(llm_cfg)
    
    rows = []
    step_progress = st.progress(0)
    step_status = st.empty()
    step_container = st.container()
    
    with step_container:
        for i, step in enumerate(steps, 1):
            # Update progress
            progress_pct = (i / len(steps))
            step_progress.progress(progress_pct)
            
            desc = step.get('description', '')[:50]
            step_status.text(f"Analyzing step {i}/{len(steps)}: {desc}...")
            
            try:
                video_res = video_agent.validate_step(step, events)
                test_res = test_agent.check(step, test_result)
                final = judge.decide(step, video_res, test_res)
                
                rows.append({
                    "step_id": step["id"],
                    "description": step["description"],
                    "video": video_res,
                    "test": test_res,
                    "final": final.get("final", "error"),
                    "reason": final.get("reason", "Unknown")
                })
            except Exception as e:
                st.warning(f"⚠️ Error processing step {i}: {str(e)}")
                rows.append({
                    "step_id": step["id"],
                    "description": step["description"],
                    "video": {"verdict": "error", "reason": str(e)},
                    "test": {"consistent": "error", "reason": str(e)},
                    "final": "error",
                    "reason": str(e)
                })
    
    step_status.empty()
    st.success("✓ Analysis complete")
    
    # Step 5: Generate reports
    status_placeholder.info("📊 Step 5/5: Generating reports...")
    progress_bar.progress(100)
    
    out_csv = os.path.join(BASE, "deviation_report.csv")
    out_json = os.path.join(BASE, "deviation_report.json")
    
    write_report(rows, out_csv, out_json)
    summary = generate_summary(rows)
    
    st.success("✓ Reports generated")
    
    return rows, summary

# Sidebar
with st.sidebar:
    st.title("🎥 Video Analysis Control")
    st.divider()
    
    # Input mode selection
    st.subheader("📁 Input Mode")
    
    input_mode = st.radio(
        "Choose input source:",
        options=["Sample Data", "Upload Files"],
        key="input_mode_radio"
    )
    
    if input_mode != st.session_state.input_mode:
        st.session_state.input_mode = input_mode
        st.session_state.analysis_complete = False
        st.session_state.results = None
    
    st.divider()
    st.subheader("Configuration")
    
    # Check environment
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        st.success("✓ GEMINI_API_KEY configured")
    else:
        st.error("❌ GEMINI_API_KEY not configured")
    
    st.divider()
    
    # Mode-specific configuration
    if input_mode == "Sample Data":
        st.subheader("Sample Input Files")
        
        # Validate sample inputs
        input_errors = validate_inputs('sample')
        if input_errors:
            st.error("⚠️ Missing input files:")
            for error in input_errors:
                st.text(f"  • {error}")
        else:
            st.success("✓ All sample files present")
        
        st.divider()
        st.subheader("Actions")
        
        # Run analysis button
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
            if not input_errors and gemini_key:
                st.session_state.analysis_started = True
                st.rerun()
    
    else:  # Upload mode
        st.subheader("Upload Input Files")
        st.info("Upload the three required files to proceed with analysis")
        
        # File uploads
        planning_log_upload = st.file_uploader(
            "1. Planning Log (JSON)",
            type=['json'],
            key='planning_log_upload'
        )
        if planning_log_upload:
            st.session_state.uploaded_files['planning_log'] = planning_log_upload
            st.success("✓ Planning log uploaded")
        
        video_uploads = st.file_uploader(
            "2. Video File(s) (WebM/MP4)",
            type=['webm', 'mp4'],
            accept_multiple_files=True,
            key='video_upload'
        )
        if video_uploads:
            st.session_state.uploaded_files['videos'] = video_uploads
            total_mb = sum(v.size for v in video_uploads) / (1024 * 1024)
            st.success(f"✓ {len(video_uploads)} video(s) uploaded ({total_mb:.1f} MB)")
        
        test_xml_upload = st.file_uploader(
            "3. Test Result (XML)",
            type=['xml'],
            key='test_xml_upload'
        )
        if test_xml_upload:
            st.session_state.uploaded_files['test_xml'] = test_xml_upload
            st.success("✓ Test result uploaded")
        
        st.divider()
        
        # Validate uploads
        input_errors = validate_inputs('upload')
        if input_errors:
            st.warning("⚠️ Missing files:")
            for error in input_errors:
                st.text(f"  • {error}")
        else:
            st.success("✓ All files uploaded!")
        
        st.divider()
        st.subheader("Actions")
        
        # Run analysis button
        if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
            if not input_errors and gemini_key:
                st.session_state.analysis_started = True
                st.rerun()
    
    st.divider()
    
    # Download reports button (available after analysis)
    if st.session_state.analysis_complete:
        st.subheader("Download Results")
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                with open("deviation_report.csv", "r") as f:
                    st.download_button(
                        label="📥 CSV Report",
                        data=f.read(),
                        file_name="deviation_report.csv",
                        mime="text/csv"
                    )
            except FileNotFoundError:
                st.warning("CSV report not found")
        
        with col2:
            try:
                with open("deviation_report.json", "r") as f:
                    st.download_button(
                        label="📥 JSON Report",
                        data=f.read(),
                        file_name="deviation_report.json",
                        mime="application/json"
                    )
            except FileNotFoundError:
                st.warning("JSON report not found")

# Main content
st.title("🎥 Video Analysis")
st.markdown("**Step-by-step video analysis with multi-agent validation**")

# Run analysis if started
if st.session_state.analysis_started and not st.session_state.analysis_complete:
    st.divider()
    mode = 'sample' if st.session_state.input_mode == "Sample Data" else 'upload'
    results, summary = run_analysis(mode)
    st.session_state.results = results
    st.session_state.summary = summary
    st.session_state.analysis_complete = True
    st.session_state.analysis_started = False

# Display results if available
if st.session_state.analysis_complete and st.session_state.results:
    st.divider()
    st.success("✅ Analysis Complete!")
    
    results = st.session_state.results
    summary = st.session_state.summary
    
    # Summary metrics
    st.subheader("📊 Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Steps", summary['total_steps'])
    
    with col2:
        st.metric("✓ OK Steps", summary['ok_steps'], 
                 delta=f"{(summary['ok_steps']/summary['total_steps']*100):.1f}%" if summary['total_steps'] > 0 else "0%")
    
    with col3:
        st.metric("✗ Deviations", summary['deviation_steps'],
                 delta_color="off")
    
    with col4:
        st.metric("Compliance Rate", summary['compliance_rate'])
    
    st.divider()
    
    # Compliance chart
    st.subheader("📈 Overall Compliance")
    
    status_counts = {
        'OK': summary['ok_steps'],
        'Deviation': summary['deviation_steps']
    }
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        chart_data = pd.DataFrame({
            'Status': list(status_counts.keys()),
            'Count': list(status_counts.values())
        })
        st.bar_chart(chart_data.set_index('Status'))
    
    with col2:
        st.markdown("**Statistics**")
        st.write(f"- **Compliance Rate:** {summary['compliance_rate']}")
        st.write(f"- **OK:** {summary['ok_steps']}/{summary['total_steps']}")
        st.write(f"- **Deviations:** {summary['deviation_steps']}/{summary['total_steps']}")
        
        if summary['total_steps'] > 0:
            deviation_rate = (summary['deviation_steps'] / summary['total_steps'] * 100)
            st.write(f"- **Deviation Rate:** {deviation_rate:.1f}%")
    
    st.divider()
    
    # Step-wise detailed view
    st.subheader("📋 Step-by-Step Analysis")
    
    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["All Steps", "Deviations Only", "OK Steps"])
    
    # Helper function to create step cards
    def display_step_card(step_idx, step_data):
        """Display a single step result card"""
        step_id = step_data['step_id']
        description = step_data['description']
        final_status = step_data['final']
        reason = step_data['reason']
        
        video_info = step_data.get('video', {}) if isinstance(step_data.get('video'), dict) else {}
        test_info = step_data.get('test', {}) if isinstance(step_data.get('test'), dict) else {}
        
        # Color based on final status
        if final_status.lower() == 'ok':
            status_color = "✅"
            border_color = "#10b981"
        elif final_status.lower() == 'deviation':
            status_color = "❌"
            border_color = "#ef4444"
        else:
            status_color = "⚠️"
            border_color = "#f59e0b"
        
        with st.container(border=True):
            # Header
            header_col1, header_col2, header_col3 = st.columns([1, 4, 1])
            
            with header_col1:
                st.markdown(f"### {status_color}")
            
            with header_col2:
                st.markdown(f"**Step {step_id}:** {description}")
            
            with header_col3:
                st.markdown(f"`{final_status.upper()}`")
            
            # Details
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**📹 Video Analysis**")
                if video_info:
                    video_verdict = video_info.get('verdict', 'unknown')
                    video_verdict = str(video_verdict).upper()
                    video_reason = video_info.get('reason', 'N/A')
                else:
                    video_verdict = 'N/A'
                    video_reason = 'N/A'
                st.write(f"Verdict: `{video_verdict}`")
                st.caption(f"Reason: {video_reason[:80]}..." if len(str(video_reason)) > 80 else f"Reason: {video_reason}")
            
            with col2:
                st.markdown("**🧪 Test Check**")
                if test_info:
                    test_verdict = test_info.get('consistent', 'unknown')
                    test_verdict = str(test_verdict).upper()
                    test_reason = test_info.get('reason', 'N/A')
                else:
                    test_verdict = 'N/A'
                    test_reason = 'N/A'
                st.write(f"Consistent: `{test_verdict}`")
                st.caption(f"Reason: {test_reason[:80]}..." if len(str(test_reason)) > 80 else f"Reason: {test_reason}")
            
            with col3:
                st.markdown("**⚖️ Judge Decision**")
                st.write(f"Final: `{final_status.upper()}`")
                st.caption(f"Reason: {reason[:80]}..." if len(str(reason)) > 80 else f"Reason: {reason}")
            
            # Expandable detail section
            with st.expander("🔍 Full Details"):
                st.markdown("**Complete Video Analysis**")
                if video_info:
                    st.json(video_info)
                else:
                    st.write(str(step_data.get('video', 'N/A')))
                
                st.markdown("**Complete Test Analysis**")
                if test_info:
                    st.json(test_info)
                else:
                    st.write(str(step_data.get('test', 'N/A')))
                
                st.markdown("**Complete Judge Decision**")
                st.write({
                    "verdict": final_status,
                    "reason": reason
                })
    
    # Tab 1: All Steps
    with tab1:
        st.write(f"Showing all {len(results)} steps")
        for idx, result in enumerate(results, 1):
            display_step_card(idx, result)
    
    # Tab 2: Deviations Only
    with tab2:
        deviations = [r for r in results if r['final'].lower() == 'deviation']
        if deviations:
            st.write(f"Found {len(deviations)} deviation(s)")
            for idx, result in enumerate(deviations, 1):
                display_step_card(idx, result)
        else:
            st.success("✅ No deviations found! All steps passed validation.")
    
    # Tab 3: OK Steps
    with tab3:
        ok_steps = [r for r in results if r['final'].lower() == 'ok']
        if ok_steps:
            st.write(f"Found {len(ok_steps)} OK step(s)")
            for idx, result in enumerate(ok_steps, 1):
                display_step_card(idx, result)
        else:
            st.info("ℹ️ No OK steps found.")

else:
    # Initial state
    st.info("👈 Select input mode in the sidebar and click **Start Analysis** to begin")
    
    st.divider()
    
    st.markdown("""
    ## 📊 Video Analysis System
    
    Analyze video walkthroughs step-by-step using multi-agent AI validation.
    
    ### Input Options:
    
    **1️⃣ Sample Data**
    - Use pre-loaded sample files from `sample_data/`
    - Quick way to test the system
    - Ideal for learning and demos
    
    **2️⃣ Upload Files**
    - Upload your own files:
      - Planning Log (JSON) - Agent steps
      - Video (WebM) - Screen recording
      - Test Result (XML) - Test outcomes
    - Analyze custom projects
    
    ### How it works:
    
    1. **Parse Planning Logs** → Extract ordered steps from agent logs
    2. **Parse Test Results** → Analyze test outcomes
    3. **Extract Event Frames** → Detect video transitions
    4. **Multi-Agent Analysis** → Validate each step against video and tests
    5. **Generate Reports** → Create comprehensive deviation reports
    
    ### Output:
    - 📊 Summary metrics and compliance rates
    - 📋 Detailed step-by-step results
    - 📥 CSV and JSON reports for export
    - 🔍 Full analysis reasoning and verdicts
    """)
