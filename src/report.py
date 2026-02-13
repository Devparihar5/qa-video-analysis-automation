import csv
import json
from typing import Dict, List


def write_report(rows: List[Dict], csv_path: str, json_path: str) -> None:
    """Write deviation report in both CSV and JSON formats."""
    write_json_report(rows, json_path)
    write_csv_report(rows, csv_path)


def _status_label(final_verdict: str) -> str:
    return "Observed" if final_verdict == "ok" else "Deviation"


def write_csv_report(rows: List[Dict], csv_path: str) -> None:
    """Write results to CSV file."""
    if not rows:
        print(f"No data to write to {csv_path}")
        return

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "step_id",
                "description",
                "result",
                "notes",
                "video_verdict",
                "video_reason",
                "test_consistent",
                "test_reason",
                "final_verdict",
                "final_reason",
            ]

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for row in rows:
                final_verdict = row.get("final", "")
                writer.writerow(
                    {
                        "step_id": row.get("step_id", ""),
                        "description": row.get("description", ""),
                        "result": _status_label(final_verdict),
                        "notes": row.get("reason", ""),
                        "video_verdict": row.get("video", {}).get("verdict", ""),
                        "video_reason": row.get("video", {}).get("reason", ""),
                        "test_consistent": row.get("test", {}).get("consistent", ""),
                        "test_reason": row.get("test", {}).get("reason", ""),
                        "final_verdict": final_verdict,
                        "final_reason": row.get("reason", ""),
                    }
                )

        print(f"CSV report written to: {csv_path}")
    except Exception as exc:
        print(f"Error writing CSV report: {exc}")


def write_json_report(rows: List[Dict], json_path: str) -> None:
    """Write results to JSON file with full detail."""
    try:
        summary = generate_summary(rows)
        report = {"summary": summary, "results": rows}

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"JSON report written to: {json_path}")
    except Exception as exc:
        print(f"Error writing JSON report: {exc}")


def generate_summary(rows: List[Dict]) -> Dict:
    """Generate summary statistics from analysis results."""
    total = len(rows)
    ok = len([r for r in rows if r.get("final") == "ok"])
    deviations = total - ok
    compliance_rate = f"{(ok / total * 100):.1f}%" if total > 0 else "0%"
    status_message = "No deviations detected." if deviations == 0 else f"{deviations} deviation(s) detected."

    return {
        "total_steps": total,
        "ok_steps": ok,
        "deviation_steps": deviations,
        "compliance_rate": compliance_rate,
        "status_message": status_message,
    }
