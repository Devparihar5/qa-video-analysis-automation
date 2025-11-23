import json
import xml.etree.ElementTree as ET
from typing import List, Dict, Any


def parse_planning_log(log_path: str) -> List[Dict]:
    """
    Parse planning log JSON file to extract steps.
    Handles the Hercules agent format with planner_agent messages.
    
    Args:
        log_path: Path to agent_inner_logs.json
        
    Returns:
        List of step dicts with id and description
    """
    try:
        with open(log_path, 'r') as f:
            data = json.load(f)
        
        steps = []
        # Handle Hercules format: {"planner_agent": [...messages...]}
        if isinstance(data, dict):
            if 'planner_agent' in data:
                messages = data['planner_agent']
                if isinstance(messages, list):
                    # Find the first assistant message with a plan
                    for msg in messages:
                        if msg.get('role') == 'assistant':
                            content = msg.get('content', {})
                            if isinstance(content, dict) and 'plan' in content:
                                plan_text = content['plan']
                                # Split plan into numbered steps
                                plan_lines = plan_text.strip().split('\n')
                                for i, line in enumerate(plan_lines):
                                    line = line.strip()
                                    if line:  # Skip empty lines
                                        # Remove numbering (e.g., "1. ", "2. ")
                                        if line[0].isdigit() and '.' in line[:3]:
                                            description = line.split('.', 1)[1].strip()
                                        else:
                                            description = line
                                        steps.append({
                                            "id": i + 1,
                                            "description": description
                                        })
                                # Return after first plan found
                                return steps
            # Fallback for simple list format
            elif isinstance(data, list):
                for i, step in enumerate(data):
                    if isinstance(step, dict):
                        steps.append({
                            "id": step.get("id", i + 1),
                            "description": step.get("description", str(step))
                        })
                    else:
                        steps.append({
                            "id": i + 1,
                            "description": str(step)
                        })
                return steps
        
        return steps
    except Exception as e:
        print(f"Error parsing planning log: {e}")
        return []


def parse_test_result_xml(xml_path: str) -> Dict[str, Any]:
    """
    Parse test result XML file.
    
    Args:
        xml_path: Path to test_result.xml
        
    Returns:
        Dict with parsed test results
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        result = {
            "root_tag": root.tag,
            "attributes": root.attrib,
            "children": []
        }
        
        # Extract test cases and results
        for child in root:
            child_data = {
                "tag": child.tag,
                "attrib": child.attrib,
                "text": child.text.strip() if child.text else ""
            }
            result["children"].append(child_data)
        
        return result
    except Exception as e:
        print(f"Error parsing XML: {e}")
        return {"error": str(e)}


def parse_test_result_html(html_path: str) -> Dict[str, Any]:
    """
    Parse test result HTML file (alternative to XML).
    
    Args:
        html_path: Path to test result HTML
        
    Returns:
        Dict with parsed test results
    """
    try:
        with open(html_path, 'r') as f:
            content = f.read()
        
        # Basic HTML parsing
        return {
            "raw_content": content[:2000],  # First 2000 chars
            "length": len(content)
        }
    except Exception as e:
        print(f"Error parsing HTML: {e}")
        return {"error": str(e)}
