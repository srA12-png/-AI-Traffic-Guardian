import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import logging
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

@dataclass
class FireResult:
    """Dataclass representing the result of fire and smoke detection."""
    fire_detected: bool = False
    smoke_detected: bool = False
    fire_boxes: List[List[float]] = field(default_factory=list)
    smoke_boxes: List[List[float]] = field(default_factory=list)
    confidence: float = 0.0

class FireDetector:
    """Detects fire and smoke using a YOLOv8 model."""
    
    def __init__(self, config: dict):
        """Initialize YOLOv8 model for fire/smoke detection."""
        self.enabled = config.get('enabled', True)
        model_path = config.get('model_path', 'yolov8n.pt')
        self.conf_threshold = config.get('confidence_threshold', config.get('conf_threshold', 0.25))
        
        self.model = None
        if self.enabled and YOLO is not None:
            try:
                # NOTE: For initial version, use the standard YOLOv8n model and check for generic 'hot' objects. 
                # Add a comment that this should be fine-tuned on a fire/smoke dataset for production use.
                self.model = YOLO(model_path)
                logging.info(f"Loaded fire detection model from {model_path}. " 
                             "Note: Fine-tune on fire/smoke dataset for production use.")
            except Exception as e:
                logging.warning(f"Failed to load YOLO model: {e}. Fire detection disabled.")
                self.enabled = False
        else:
            if YOLO is None:
                logging.warning("ultralytics not installed. Fire detection disabled.")
            self.enabled = False

    def detect(self, frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> FireResult:
        """Run fire detection on frame or ROI crop."""
        result = FireResult()
        if not self.enabled or self.model is None:
            return result
            
        img = frame
        if roi:
            x, y, w, h = roi
            img = frame[y:y+h, x:x+w]
            
        if img.size == 0:
            return result

        try:
            preds = self.model(img, conf=self.conf_threshold, verbose=False)
            max_conf = 0.0
            
            for r in preds:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    cls_name = self.model.names[cls_id].lower()
                    
                    bbox = box.xyxy[0].tolist()
                    if roi:
                        # Adjust bounding box coordinates back to the global frame coordinate system
                        bbox[0] += roi[0]
                        bbox[1] += roi[1]
                        bbox[2] += roi[0]
                        bbox[3] += roi[1]

                    if cls_name in {"fire", "flame", "flames"}:
                        result.fire_detected = True
                        result.fire_boxes.append(bbox)
                        if conf > max_conf:
                            max_conf = conf
                    if cls_name == 'smoke':
                        result.smoke_detected = True
                        result.smoke_boxes.append(bbox)
                        if conf > max_conf:
                            max_conf = conf
            
            result.confidence = max_conf
        except Exception as e:
            logging.error(f"Error during fire detection: {e}")
            
        return result
