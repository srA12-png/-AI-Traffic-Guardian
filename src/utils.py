import cv2
import json
import yaml
import logging
import os
import tempfile
from pathlib import Path
import numpy as np
from typing import Dict, Any, List, Tuple

def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config file, return dict."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading config from {config_path}: {e}")

def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Setup Python logging with formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        ch = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

def draw_bounding_box(frame: np.ndarray, bbox: Tuple[int, int, int, int], label: str, color: Tuple[int, int, int], thickness: int = 2) -> None:
    """Draw bbox with label on frame."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

def color_for_severity(severity: str) -> Tuple[int, int, int]:
    """Return BGR color tuple for severity level."""
    severity = severity.upper()
    if severity == 'NORMAL':
        return (0, 255, 0) # Green
    elif severity == 'MODERATE':
        return (0, 165, 255) # Orange
    elif severity == 'SERIOUS':
        return (0, 0, 255) # Red
    return (255, 255, 255) # White default

def draw_severity_badge(frame: np.ndarray, severity: str, score: float, position: Tuple[int, int]) -> None:
    """Draw a colored badge showing severity level."""
    color = color_for_severity(severity)
    text = f"Severity: {severity} ({score:.2f})"
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x, y = position
    cv2.rectangle(frame, (x, y - h - 10), (x + w + 10, y + 10), color, -1)
    cv2.putText(frame, text, (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def draw_track_trail(frame: np.ndarray, track_history: List[Tuple[int, int]], color: Tuple[int, int, int] = (255, 0, 0)) -> None:
    """Draw trajectory trail for a tracked object."""
    if len(track_history) < 2:
        return
    for i in range(1, len(track_history)):
        cv2.line(frame, track_history[i-1], track_history[i], color, 2)

ALERT_DETECTOR_REVISION = 3


def create_alert_json(frame_idx: int, fps: float, severity: str, score: float, details_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Create structured JSON alert dict with timestamp."""
    timestamp = max(0, frame_idx - 1) / fps if fps > 0 else 0.0
    return {
        "detector_revision": ALERT_DETECTOR_REVISION,
        "frame_idx": frame_idx,
        "timestamp_sec": timestamp,
        "severity": severity,
        "score": score,
        "score_kind": "uncalibrated_visual_severity_index",
        "details": details_dict
    }

def save_alerts(alerts_list: List[Dict[str, Any]], output_path: str) -> None:
    """Save alerts to JSON file."""
    target = Path(output_path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                     delete=False, suffix=".tmp") as pending:
        try:
            json.dump(alerts_list, pending, indent=4)
            pending.close()
            os.replace(pending.name, target)
        finally:
            pending.close()
            Path(pending.name).unlink(missing_ok=True)


class VideoWriter:
    """Wrapper around cv2.VideoWriter with auto-codec and resolution detection."""
    def __init__(self, output_path: str, fps: float, frame_size: Tuple[int, int]):
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        codec = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, codec, fps, frame_size)
        if not self.writer.isOpened():
            raise OSError("Could not open annotated video writer")
    
    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)
        
    def release(self) -> None:
        self.writer.release()

def annotate_frame(frame: np.ndarray, detections: Any, collisions: List[Any], severity_info: Dict[str, Any]) -> np.ndarray:
    """Main annotation function that draws everything on a frame."""
    annotated = frame.copy()
    # Add implementation here based on specific data structures of detections, collisions, etc.
    return annotated
