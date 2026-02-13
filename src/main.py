import os

from dotenv import load_dotenv

from src.agents import JudgeAgent, TestAgent, VideoWalkthroughAgent
from src.parsers import parse_planning_log, parse_test_result_xml
from src.report import generate_summary, write_report
from src.video_events import extract_event_frames_from_videos

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", 1.0))

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not set in environment variables")

llm_cfg = {
    "api_key": GEMINI_API_KEY,
    "model": GEMINI_MODEL,
    "temperature": GEMINI_TEMPERATURE,
}

BASE = os.path.dirname(__file__)
inputs = os.path.join(BASE, "..", "sample_data")
event_frames_dir = os.path.join(BASE, "event_frames")

planning_log = os.getenv("PLANNING_LOG_PATH", os.path.join(inputs, "sample_planning_log.json"))
xml = os.getenv("TEST_RESULT_XML_PATH", os.path.join(inputs, "sample_test_result.xml"))

video_paths_env = os.getenv("VIDEO_PATHS")
if video_paths_env:
    video_paths = [p.strip() for p in video_paths_env.split(",") if p.strip()]
else:
    video_paths = [os.getenv("VIDEO_PATH", os.path.join(inputs, "sample_video.mp4"))]

if not os.path.exists(planning_log):
    raise FileNotFoundError(f"Planning log not found: {planning_log}")
if not os.path.exists(xml):
    raise FileNotFoundError(f"Test result XML not found: {xml}")
for video in video_paths:
    if not os.path.exists(video):
        raise FileNotFoundError(f"Video not found: {video}")

print("\n" + "=" * 60)
print("Video Analysis Agent")
print("=" * 60)

print("\n[1/5] Extracting planned steps...")
steps = parse_planning_log(planning_log)
print(f"  ✓ Found {len(steps)} steps")

print("\n[2/5] Parsing final test output...")
test_result = parse_test_result_xml(xml)
print("  ✓ Test output parsed")

print("\n[3/5] Extracting event frames from video evidence...")
events = extract_event_frames_from_videos(video_paths, event_frames_dir)
print(f"  ✓ Extracted {len(events)} frames from {len(video_paths)} video(s)")

print("\n[4/5] Running analysis...")
video_agent = VideoWalkthroughAgent(llm_cfg)
test_agent = TestAgent(llm_cfg)
judge = JudgeAgent(llm_cfg)

rows = []
for i, step in enumerate(steps, 1):
    print(f"  [{i:2d}/{len(steps)}] {step.get('description', '')[:45]}...", end=" ", flush=True)

    video_res = video_agent.validate_step(step, events)
    test_res = test_agent.check(step, test_result)
    final = judge.decide(step, video_res, test_res)

    print("✓")

    rows.append(
        {
            "step_id": step["id"],
            "description": step["description"],
            "video": video_res,
            "test": test_res,
            "final": final.get("final", "error"),
            "reason": final.get("reason", "Unknown"),
        }
    )

print("\n[5/5] Generating reports...")
out_csv = os.path.join(BASE, "..", "deviation_report.csv")
out_json = os.path.join(BASE, "..", "deviation_report.json")

write_report(rows, out_csv, out_json)

summary = generate_summary(rows)
print(f"\n  Total steps: {summary['total_steps']}")
print(f"  OK steps: {summary['ok_steps']}")
print(f"  Deviations: {summary['deviation_steps']}")
print(f"  Compliance: {summary['compliance_rate']}")
print(f"  Outcome: {summary['status_message']}")

print("\n" + "=" * 60)
print("✓ Complete!")
print(f"  CSV: {out_csv}")
print(f"  JSON: {out_json}")
print("=" * 60 + "\n")
