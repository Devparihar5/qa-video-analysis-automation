import os
from typing import Dict, List

import cv2
import numpy as np


def extract_event_frames(video_path: str, out_dir: str, diff_threshold: float = 0.05) -> List[Dict]:
    """
    Extract event frames from a single video using frame-difference spikes.
    """
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    ret, prev = cap.read()
    if not ret:
        raise RuntimeError("Could not read first frame from video")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    events: List[Dict] = []
    index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(np.abs(gray.astype(float) - prev_gray.astype(float))) / 255.0)

        if diff >= diff_threshold:
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            out_path = os.path.join(out_dir, f"event_{index:04d}_{int(ts * 1000)}ms.jpg")
            cv2.imwrite(out_path, frame)
            events.append({"timestamp": ts, "path": out_path, "diff": diff})
            index += 1

        prev_gray = gray

    cap.release()
    return events


def extract_event_frames_from_videos(
    video_paths: List[str],
    out_dir: str,
    diff_threshold: float = 0.05,
) -> List[Dict]:
    """
    Extract event frames from one or more videos and merge into one timeline list.

    Each event includes:
    - source_video: absolute source path
    - video_index: index in provided list
    - local_timestamp: seconds within that specific video
    """
    all_events: List[Dict] = []
    for idx, video_path in enumerate(video_paths):
        per_video_dir = os.path.join(out_dir, f"video_{idx + 1:02d}")
        events = extract_event_frames(video_path, per_video_dir, diff_threshold=diff_threshold)
        for event in events:
            enriched = {
                **event,
                "source_video": video_path,
                "video_index": idx,
                "local_timestamp": event["timestamp"],
            }
            all_events.append(enriched)

    # Keep deterministic order by declared video order then timestamp.
    all_events.sort(key=lambda e: (e.get("video_index", 0), e.get("local_timestamp", 0.0)))
    return all_events
