"""Agents using google-generativeai with Pydantic validation."""
import base64
import json
import re
from typing import Dict, List

import google.generativeai as genai

from src.models import FrameValidationResponse


def parse_json_response(text: str, attempts: int = 3) -> dict:
    """Extract and parse JSON from model response with retries."""
    for attempt in range(attempts):
        try:
            cleaned = text
            if "```json" in cleaned:
                cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0]
            elif "```" in cleaned:
                parts = cleaned.split("```")
                if len(parts) >= 2:
                    cleaned = parts[1]

            cleaned = cleaned.strip().strip("`")
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}")
            if start_idx != -1 and end_idx != -1:
                cleaned = cleaned[start_idx : end_idx + 1]

            return json.loads(cleaned)
        except json.JSONDecodeError:
            if attempt == attempts - 1:
                raise
            text = text.replace("\n", " ").replace('\\"', '"')

    raise ValueError("Could not parse JSON from response")


class StepAgent:
    """Extracts ordered steps from planning logs."""

    def __init__(self, llm_cfg: Dict):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    def extract(self, planning_log_text: str) -> List[Dict]:
        prompt = f"""Extract ordered steps from the planning log.
Return ONLY a valid JSON array where each item has exactly these fields:
- \"id\": integer (1, 2, 3, etc)
- \"description\": string

Planning log:
{planning_log_text[:4000]}

Return only the JSON array, starting with [ and ending with ]."""

        try:
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            result = parse_json_response(response.text)
            return result if isinstance(result, list) else []
        except Exception:
            return []


class VideoWalkthroughAgent:
    """Validates planned steps by examining event frames from one or more videos."""

    def __init__(self, llm_cfg: Dict):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    def validate_step(self, step: Dict, event_frames: List[Dict]) -> Dict:
        model = genai.GenerativeModel(self.model_name)

        for i, event in enumerate(event_frames):
            try:
                with open(event["path"], "rb") as img:
                    frame_bytes = img.read()
            except Exception:
                continue

            frame_b64 = base64.standard_b64encode(frame_bytes).decode("utf-8")
            prompt_text = f"""Analyze this video frame screenshot to assess step completion.

Step to evaluate: {step['description']}
Frame timestamp: {event.get('local_timestamp', event.get('timestamp', 0.0)):.2f} seconds
Video index: {event.get('video_index', 0) + 1}
Frame number: {i + 1} of {len(event_frames)}

Respond with ONLY a JSON object (no markdown, no code blocks) with fields:
{{
  \"progress\": boolean,
  \"done\": boolean,
  \"reason\": string
}}"""

            try:
                response = model.generate_content(
                    [
                        {"mime_type": "image/jpeg", "data": frame_b64},
                        prompt_text,
                    ]
                )
                parsed = FrameValidationResponse(**parse_json_response(response.text))
            except Exception:
                continue

            if parsed.done:
                return {
                    "step_id": step["id"],
                    "verdict": "observed",
                    "reason": parsed.reason,
                    "timestamp": event.get("local_timestamp", event.get("timestamp")),
                    "source_video": event.get("source_video"),
                    "video_index": event.get("video_index", 0),
                    "frame_index": i,
                }

        return {
            "step_id": step["id"],
            "verdict": "not_observed",
            "reason": "Step not completed in analyzed video evidence",
        }


class TestAgent:
    """Checks final test-output consistency with each claimed planned step."""

    def __init__(self, llm_cfg: Dict):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    @staticmethod
    def _collect_failure_texts(node: Dict) -> List[str]:
        texts: List[str] = []
        if not isinstance(node, dict):
            return texts

        if node.get("tag") == "failure":
            msg = (node.get("attrib", {}).get("message", "") + " " + node.get("text", "")).strip()
            if msg:
                texts.append(msg.lower())

        for child in node.get("children", []):
            texts.extend(TestAgent._collect_failure_texts(child))
        return texts

    @staticmethod
    def _keyword_overlap_score(step_description: str, failure_text: str) -> int:
        step_tokens = set(re.findall(r"[a-z0-9]{3,}", step_description.lower()))
        if not step_tokens:
            return 0
        return sum(1 for token in step_tokens if token in failure_text)

    def check(self, step: Dict, test_result: Dict) -> Dict:
        if test_result.get("error"):
            return {"consistent": False, "reason": f"Unable to parse test output: {test_result['error']}"}

        failures: List[str] = []
        for child in test_result.get("children", []):
            failures.extend(self._collect_failure_texts(child))

        if not failures:
            return {"consistent": True, "reason": "No failures found in final test output"}

        step_description = step.get("description", "")
        best_score = 0
        best_failure = ""
        for failure in failures:
            score = self._keyword_overlap_score(step_description, failure)
            if score > best_score:
                best_score = score
                best_failure = failure

        if best_score >= 2:
            return {
                "consistent": False,
                "reason": f"Test output failure aligns with this step: {best_failure[:180]}",
            }

        return {"consistent": True, "reason": "Failures exist but do not strongly map to this step"}


class JudgeAgent:
    """Makes final deviation verdicts."""

    def __init__(self, llm_cfg: Dict):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    def decide(self, step: Dict, video_result: Dict, test_result: Dict) -> Dict:
        video_verdict = video_result.get("verdict", "not_observed")
        test_consistent = test_result.get("consistent", True)

        if video_verdict == "observed" and test_consistent:
            return {
                "final": "ok",
                "reason": "Observed in video and consistent with final test output",
            }
        if video_verdict == "not_observed" and not test_consistent:
            return {
                "final": "deviation",
                "reason": "Not visible in video and test output indicates related failure",
            }
        if video_verdict == "not_observed":
            return {
                "final": "deviation",
                "reason": "Claimed action not visible in provided video evidence",
            }
        if not test_consistent:
            return {
                "final": "deviation",
                "reason": "Video appears valid, but final test output indicates inconsistency",
            }

        return {"final": "ok", "reason": "No deviation detected for this step"}
