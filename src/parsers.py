import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List


def _extract_steps_from_text(plan_text: str) -> List[Dict[str, Any]]:
    """Extract ordered steps from free-form plan text."""
    steps: List[Dict[str, Any]] = []
    for raw_line in plan_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Match common numbering styles: "1.", "1)", "- "
        match = re.match(r"^(?:\d+\s*[\.)]|[-*])\s*(.+)$", line)
        description = match.group(1).strip() if match else line
        if description:
            steps.append({"id": len(steps) + 1, "description": description})

    return steps


def parse_planning_log(log_path: str) -> List[Dict[str, Any]]:
    """
    Parse planning log JSON file to extract intended execution steps.

    Supports multiple common Hercules-like formats:
    - {"planner_agent": [{"role": "assistant", "content": {"plan": "..."}}]}
    - {"steps": [...]} or {"plan": [...]} where list members are str/dict
    - top-level JSON list of str/dict
    """
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        print(f"Error parsing planning log: {exc}")
        return []

    def _normalize_step_items(items: List[Any]) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for i, item in enumerate(items, start=1):
            if isinstance(item, dict):
                description = (
                    item.get("description")
                    or item.get("step")
                    or item.get("action")
                    or str(item)
                )
                normalized.append({"id": item.get("id", i), "description": str(description).strip()})
            else:
                normalized.append({"id": i, "description": str(item).strip()})
        return [s for s in normalized if s["description"]]

    if isinstance(data, list):
        return _normalize_step_items(data)

    if isinstance(data, dict):
        for key in ("steps", "plan", "actions"):
            if key in data and isinstance(data[key], list):
                return _normalize_step_items(data[key])
            if key in data and isinstance(data[key], str):
                return _extract_steps_from_text(data[key])

        # Hercules planner_agent conversational format
        messages = data.get("planner_agent")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, dict):
                    if isinstance(content.get("plan"), str):
                        steps = _extract_steps_from_text(content["plan"])
                        if steps:
                            return steps
                    if isinstance(content.get("steps"), list):
                        steps = _normalize_step_items(content["steps"])
                        if steps:
                            return steps
                elif isinstance(content, str):
                    steps = _extract_steps_from_text(content)
                    if steps:
                        return steps

    return []


def _parse_xml_element(elem: ET.Element) -> Dict[str, Any]:
    """Recursively parse an XML element into a nested dict."""
    return {
        "tag": elem.tag,
        "attrib": dict(elem.attrib),
        "text": (elem.text or "").strip(),
        "children": [_parse_xml_element(child) for child in list(elem)],
    }


def parse_test_result_xml(xml_path: str) -> Dict[str, Any]:
    """
    Parse test-result XML into a nested structure preserving children.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        return {
            "root_tag": root.tag,
            "attributes": dict(root.attrib),
            "children": [_parse_xml_element(child) for child in list(root)],
        }
    except Exception as exc:
        print(f"Error parsing XML: {exc}")
        return {"error": str(exc), "children": []}


def parse_test_result_html(html_path: str) -> Dict[str, Any]:
    """Parse test result HTML file (fallback parser)."""
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()

        return {"raw_content": content[:2000], "length": len(content)}
    except Exception as exc:
        print(f"Error parsing HTML: {exc}")
        return {"error": str(exc)}
