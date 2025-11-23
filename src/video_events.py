import cv2
import numpy as np
import os
from typing import List, Dict


def extract_event_frames(video_path: str, out_dir: str, diff_threshold: float = 0.05) -> List[Dict]:
    """
    Extract frames from video based on significant UI changes.
    
    Uses frame-to-frame difference detection to identify event frames.
    No OCR required - purely visual event detection.
    
    Args:
        video_path: Path to video file
        out_dir: Output directory for extracted frames
        diff_threshold: Sensitivity threshold for change detection (0.0-1.0)
        
    Returns:
        List of dicts with timestamp and path for each event frame
    """
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ret, prev = cap.read()
    if not ret:
        raise RuntimeError("Could not read first frame from video")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    events = []
    index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculate mean absolute difference
        diff = np.mean(np.abs(gray.astype(float) - prev_gray.astype(float))) / 255.0

        if diff >= diff_threshold:
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            out_path = os.path.join(out_dir, f"event_{index:04d}_{int(ts*1000)}ms.jpg")
            cv2.imwrite(out_path, frame)
            events.append({"timestamp": ts, "path": out_path})
            index += 1

        prev_gray = gray

    cap.release()
    return events
