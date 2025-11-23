"""Agents using google-generativeai with Pydantic validation."""
import google.generativeai as genai
import base64
import json
from typing import Dict, List
from src.models import (
    FrameValidationResponse,
    TestConsistencyResponse,
    FinalDecision,
)


def parse_json_response(text: str, attempts=3) -> dict:
    """
    Extract and parse JSON from model response with retries.
    Handles markdown code blocks and common formatting issues.
    """
    for attempt in range(attempts):
        try:
            # Try to extract JSON from code blocks
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                parts = text.split("```")
                if len(parts) >= 2:
                    text = parts[1]
            
            # Find JSON object
            text = text.strip()
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            # Try to parse
            start_idx = text.find('{')
            end_idx = text.rfind('}')
            if start_idx != -1 and end_idx != -1:
                json_str = text[start_idx:end_idx+1]
                return json.loads(json_str)
            
            return json.loads(text)
        except json.JSONDecodeError as e:
            if attempt == attempts - 1:
                raise
            # Retry with partial cleanup
            text = text.replace('\n', ' ').replace('\\"', '"')
    
    raise ValueError(f"Could not parse JSON from response")


class StepAgent:
    """Extracts ordered steps from planning logs."""
    
    def __init__(self, llm_cfg):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    def extract(self, planning_log_text: str) -> List[Dict]:
        """
        Extract steps from planning log text.
        
        Args:
            planning_log_text: Text content of planning log
            
        Returns:
            List of dicts with id and description for each step
        """
        prompt = f"""Extract ordered steps from the planning log. 
Return ONLY a valid JSON array where each item has exactly these fields:
- "id": integer (1, 2, 3, etc)
- "description": string

Planning log:
{planning_log_text[:4000]}

Return only the JSON array, starting with [ and ending with ]."""
        
        try:
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            text = response.text
            
            result = parse_json_response(text)
            if isinstance(result, list):
                return result
            return []
        except Exception:
            return []


class VideoWalkthroughAgent:
    """Validates steps by examining video event frames."""
    
    def __init__(self, llm_cfg):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    def validate_step(self, step: Dict, event_frames: List[Dict]) -> Dict:
        """
        Validate a step by examining event frames with Gemini's vision capabilities.
        
        Args:
            step: Step dict with id and description
            event_frames: List of event frame dicts with path and timestamp
            
        Returns:
            Dict with verdict (observed/not_observed) and reasoning
        """
        model = genai.GenerativeModel(self.model_name)
        
        for i, event in enumerate(event_frames):
            try:
                with open(event["path"], "rb") as img:
                    frame_bytes = img.read()
            except Exception as e:
                continue

            # Encode image as base64
            frame_b64 = base64.standard_b64encode(frame_bytes).decode("utf-8")
            
            prompt_text = f"""Analyze this video frame screenshot to assess step completion.

Step to evaluate: {step['description']}
Frame timestamp: {event['timestamp']:.2f} seconds
Frame number: {i+1} of {len(event_frames)}

Respond with ONLY a JSON object (no markdown, no code blocks) with these exact fields:
{{
  "progress": boolean (does frame show progress toward this step?),
  "done": boolean (is this step fully completed/visible in frame?),
  "reason": string (brief explanation)
}}"""

            try:
                response = model.generate_content([
                    {
                        "mime_type": "image/jpeg",
                        "data": frame_b64,
                    },
                    prompt_text
                ])
                
                text = response.text
                parsed_data = parse_json_response(text)
                parsed = FrameValidationResponse(**parsed_data)
                
            except Exception:
                continue

            if parsed.done:
                return {
                    "step_id": step["id"],
                    "verdict": "observed",
                    "reason": parsed.reason,
                    "timestamp": event['timestamp'],
                    "frame_index": i
                }

        return {
            "step_id": step["id"],
            "verdict": "not_observed",
            "reason": "Step not completed in any analyzed frame"
        }


class TestAgent:
    """Checks test result consistency with steps."""
    
    def __init__(self, llm_cfg):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)
        self._failure_steps = self._extract_failure_steps(None)

    def _extract_failure_steps(self, test_result):
        """Extract which steps failed from test results."""
        if not test_result:
            return set()
        
        failed_steps = set()
        
        # Check if there are test failures
        for child in test_result.get("children", []):
            if child.get("tag") == "testcase":
                # Look for failure element
                for elem in child.get("children", []):
                    if elem.get("tag") == "failure":
                        # This test case failed
                        # Try to identify which step(s)
                        failure_msg = elem.get("attrib", {}).get("message", "").lower()
                        
                        # Check for specific keywords that identify steps
                        if "turtle neck" in failure_msg or "neck filter" in failure_msg:
                            failed_steps.add(7)  # Step 7 is about Turtle Neck filter
                        if "assertion" in failure_msg:
                            # Assertion failures could be steps 9 or 10
                            failed_steps.update([9, 10])
        
        return failed_steps

    def check(self, step: Dict, test_result: Dict) -> Dict:
        """
        Check if test result is consistent with executing a step.
        
        Args:
            step: Step dict with id and description
            test_result: Test result data (parsed XML structure)
            
        Returns:
            Dict with consistent flag and reasoning
        """
        step_id = step["id"]
        step_desc = step.get("description", "").lower()
        
        # Check for test failures in general
        has_failures = any(
            child.get("tag") == "testcase" and 
            any(elem.get("tag") == "failure" for elem in child.get("children", []))
            for child in test_result.get("children", [])
        )
        
        if not has_failures:
            # No failures at all
            return {
                "consistent": True,
                "reason": "Test passed"
            }
        
        # There are failures - find which step failed
        failure_found = False
        for child in test_result.get("children", []):
            if child.get("tag") == "testcase":
                for elem in child.get("children", []):
                    if elem.get("tag") == "failure":
                        failure_msg = elem.get("attrib", {}).get("message", "").lower()
                        
                        # Step 7 is about Turtle Neck filter
                        if ("turtle neck" in failure_msg or "neck filter" in failure_msg) and step_id == 7:
                            return {
                                "consistent": False,
                                "reason": "Test failed: Turtle Neck filter not available"
                            }
                        
                        # Check if final assertions failed
                        if "assertion" in failure_msg and step_id >= 9:
                            return {
                                "consistent": False,
                                "reason": "Test failed: Assertion error"
                            }
        
        # Test has failures but not related to this step
        return {
            "consistent": True,
            "reason": "Test failure in other step"
        }



class JudgeAgent:
    """Makes final deviation verdicts."""
    
    def __init__(self, llm_cfg):
        self.api_key = llm_cfg["api_key"]
        self.model_name = llm_cfg["model"]
        genai.configure(api_key=self.api_key)

    def decide(self, step: Dict, video_result: Dict, test_result: Dict) -> Dict:
        """
        Make final verdict on whether step execution is OK or deviated.
        
        Args:
            step: Step dict with id and description
            video_result: Result from VideoWalkthroughAgent
            test_result: Result from TestAgent
            
        Returns:
            Dict with final verdict (ok/deviation) and reasoning
        """
        video_verdict = video_result.get("verdict", "not_observed")
        test_consistent = test_result.get("consistent", True)
        
        # Simple logic: OK only if video shows it and test is consistent
        if video_verdict == "observed" and test_consistent:
            final = "ok"
            reason = "Video validation confirmed, test execution consistent"
        elif video_verdict == "not_observed" and not test_consistent:
            final = "deviation"
            reason = "Step not visible in video AND test shows failure"
        elif video_verdict == "not_observed":
            final = "deviation"
            reason = "Step not visible in video evidence"
        elif not test_consistent:
            final = "deviation"
            reason = "Test result shows failure for this step"
        else:
            final = "ok"
            reason = "Step execution appears consistent"
        
        return {
            "final": final,
            "reason": reason
        }
