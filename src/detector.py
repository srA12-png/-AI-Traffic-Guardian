import torch
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from ultralytics import YOLO

@dataclass
class DetectionResult:
    boxes: List[List[float]]
    track_ids: List[int]
    classes: List[int]
    confidences: List[float]
    class_names: List[str]

class ObjectDetector:
    """YOLO-based object detector and tracker."""
    
    # 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
    TARGET_CLASSES = {0, 1, 2, 3, 5, 7} 

    def __init__(self, config: Dict[str, Any]):
        """Load YOLO11 model from config, set device (auto-detect CUDA/CPU)."""
        model_path = config.get("model_path", "yolo11s.pt")
        self.conf_threshold = config.get("confidence_threshold", 0.5)
        device = config.get("device", "auto")
        
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.image_size = config.get("image_size", 640)
        self.iou_threshold = config.get("iou_threshold", 0.45)
        self.half = self.device != "cpu" and torch.cuda.is_available()
        if self.device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), config.get("cpu_threads", 4)))
        self.model = YOLO(model_path)
        self.model.to(self.device)

    def reset_tracking(self):
        """Reuse weights but discard all ByteTrack state between independent clips."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", []):
            tracker.reset()
    
    def detect_and_track(self, frame: np.ndarray) -> DetectionResult:
        """Run YOLO tracking on frame with persist=True, filter by target classes."""
        results = self.model.track(
            frame, 
            persist=True, 
            conf=self.conf_threshold,
            classes=sorted(self.TARGET_CLASSES),
            iou=self.iou_threshold,
            device=self.device,
            **({"quantize": "fp16"} if self.half else {}),
            imgsz=self.image_size,
            tracker="config/custom_tracker.yaml",
            verbose=False
        )
        
        boxes = []
        track_ids = []
        classes = []
        confidences = []
        class_names = []
        
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None and result.boxes.id is not None:
                for box, track_id, cls, conf in zip(result.boxes.xyxy, result.boxes.id, result.boxes.cls, result.boxes.conf):
                    cls_id = int(cls.item())
                    candidate = box.tolist()
                    from src.collision_detector import CollisionDetector
                    duplicate = any(
                        CollisionDetector.compute_iou(candidate, old) > .85
                        for old, old_cls in zip(boxes, classes)
                        if (cls_id == 0) == (old_cls == 0)
                    )
                    if cls_id in self.TARGET_CLASSES and not duplicate:
                        boxes.append(box.tolist())
                        track_ids.append(int(track_id.item()))
                        classes.append(cls_id)
                        confidences.append(conf.item())
                        class_names.append(result.names[cls_id])
                        
        return DetectionResult(boxes, track_ids, classes, confidences, class_names)
        
    def separate_vehicles_persons(self, result: DetectionResult) -> Tuple[DetectionResult, DetectionResult]:
        """Helper to separate vehicles vs persons from detections."""
        v_boxes, v_ids, v_cls, v_conf, v_names = [], [], [], [], []
        p_boxes, p_ids, p_cls, p_conf, p_names = [], [], [], [], []
        
        for i, cls_id in enumerate(result.classes):
            if cls_id == 0: # Person
                p_boxes.append(result.boxes[i])
                p_ids.append(result.track_ids[i])
                p_cls.append(result.classes[i])
                p_conf.append(result.confidences[i])
                p_names.append(result.class_names[i])
            else:
                v_boxes.append(result.boxes[i])
                v_ids.append(result.track_ids[i])
                v_cls.append(result.classes[i])
                v_conf.append(result.confidences[i])
                v_names.append(result.class_names[i])
                
        vehicles = DetectionResult(v_boxes, v_ids, v_cls, v_conf, v_names)
        persons = DetectionResult(p_boxes, p_ids, p_cls, p_conf, p_names)
        return vehicles, persons
