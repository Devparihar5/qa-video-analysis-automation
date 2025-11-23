import csv
import json
from typing import List, Dict


def write_report(rows: List[Dict], csv_path: str, json_path: str) -> None:
    """
    Write deviation report in both CSV and JSON formats.
    
    Args:
        rows: List of analysis result dicts
        csv_path: Output path for CSV report
        json_path: Output path for JSON report
    """
    # Write JSON report
    write_json_report(rows, json_path)
    
    # Write CSV report
    write_csv_report(rows, csv_path)


def write_csv_report(rows: List[Dict], csv_path: str) -> None:
    """
    Write results to CSV file.
    
    Args:
        rows: List of analysis result dicts
        csv_path: Output path for CSV
    """
    if not rows:
        print(f"No data to write to {csv_path}")
        return
    
    try:
        with open(csv_path, 'w', newline='') as f:
            fieldnames = [
                'step_id',
                'description',
                'video_verdict',
                'video_reason',
                'test_consistent',
                'test_reason',
                'final_verdict',
                'final_reason'
            ]
            
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for row in rows:
                writer.writerow({
                    'step_id': row.get('step_id', ''),
                    'description': row.get('description', ''),
                    'video_verdict': row.get('video', {}).get('verdict', ''),
                    'video_reason': row.get('video', {}).get('reason', ''),
                    'test_consistent': row.get('test', {}).get('consistent', ''),
                    'test_reason': row.get('test', {}).get('reason', ''),
                    'final_verdict': row.get('final', ''),
                    'final_reason': row.get('reason', '')
                })
        
        print(f"CSV report written to: {csv_path}")
    except Exception as e:
        print(f"Error writing CSV report: {e}")


def write_json_report(rows: List[Dict], json_path: str) -> None:
    """
    Write results to JSON file with full detail.
    
    Args:
        rows: List of analysis result dicts
        json_path: Output path for JSON
    """
    try:
        report = {
            "summary": {
                "total_steps": len(rows),
                "ok_steps": len([r for r in rows if r.get('final') == 'ok']),
                "deviation_steps": len([r for r in rows if r.get('final') == 'deviation'])
            },
            "results": rows
        }
        
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"JSON report written to: {json_path}")
    except Exception as e:
        print(f"Error writing JSON report: {e}")


def generate_summary(rows: List[Dict]) -> Dict:
    """
    Generate summary statistics from analysis results.
    
    Args:
        rows: List of analysis result dicts
        
    Returns:
        Summary dict with statistics
    """
    total = len(rows)
    ok = len([r for r in rows if r.get('final') == 'ok'])
    deviations = total - ok
    
    return {
        "total_steps": total,
        "ok_steps": ok,
        "deviation_steps": deviations,
        "compliance_rate": f"{(ok/total*100):.1f}%" if total > 0 else "0%"
    }
