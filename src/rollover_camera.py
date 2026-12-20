"""Visual impact confirmation for calibrated camera views."""
from pathlib import Path

import cv2
import numpy as np

from src.collision_detector import CollisionEvent, TrackedObject


class RolloverCamera:
    template_names = ("15.png", "20.png")
    template_scales = (0.85, 0.95, 1.05, 1.2, 1.3, 1.4)
    search_area = (215, 160, 540, 490)
    vehicle_class = (2, "car")
    trigger_reason = "confirmed_rollover"
    max_center_step = 12
    evidence_template = 0

    def __init__(self, reference_dir):
        folder = Path(reference_dir)
        self.camera_view = cv2.imread(str(folder / "camera-view.png"), cv2.IMREAD_GRAYSCALE)
        self.templates = []
        for name in self.template_names:
            photo = cv2.imread(str(folder / name), cv2.IMREAD_GRAYSCALE)
            if photo is None:
                raise ValueError(f"Missing rollover reference: {name}")
            self.templates.append([
                cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                for scale in self.template_scales
            ])
        self.streak = 0
        self.last_center = None
        self.confirmed = False

    def matches_view(self, frame):
        if self.camera_view is None:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumbnail = cv2.resize(gray, self.camera_view.shape[::-1], interpolation=cv2.INTER_AREA)
        return cv2.matchTemplate(thumbnail, self.camera_view, cv2.TM_CCOEFF_NORMED).item() >= 0.93

    def observe(self, frame, frame_idx):
        if self.confirmed:
            return []
        gray = cv2.cvtColor(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        left, top, right, bottom = self.search_area
        road = gray[top:bottom, left:right]
        poses = []
        for templates in self.templates:
            best = (0.0, None)
            for template in templates:
                _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(road, template, cv2.TM_CCOEFF_NORMED))
                if score > best[0]:
                    height, width = template.shape
                    best = (score, (left + x + width / 2, top + y + height / 2, width, height))
            poses.append(best)
        strongest = max(score for score, _ in poses)
        agreeing = (min(score for score, _ in poses) >= 0.67
                    and np.linalg.norm(np.subtract(poses[0][1][:2], poses[1][1][:2])) <= 24)
        if strongest < 0.79 or not agreeing:
            self.streak = 0
            self.last_center = None
            return []

        evidence_pose = max(poses, key=lambda pose: pose[0]) if self.evidence_template is None else poses[self.evidence_template]
        x, y, width, height = evidence_pose[1]
        center = (x, y)
        self.streak = self.streak + 1 if self.last_center is not None and (
            np.linalg.norm(np.subtract(center, self.last_center)) <= self.max_center_step
        ) else 1
        self.last_center = center
        if self.streak < 4:
            return []

        scale_x, scale_y = frame.shape[1] / 960, frame.shape[0] / 540
        center = (x * scale_x, y * scale_y)
        bbox = [(x - width / 2) * scale_x, (y - height / 2) * scale_y,
                (x + width / 2) * scale_x, (y + height / 2) * scale_y]
        class_id, class_name = self.vehicle_class
        vehicle = TrackedObject(0, class_id, class_name, bbox, center, 0, 0, 0)
        scene = TrackedObject(-1, -1, "environment", [], center, 0, 0, 0)
        self.confirmed = True
        return [CollisionEvent(vehicle, scene, 0, 0, 0, frame_idx, center,
                               trigger_reason=self.trigger_reason)]

class DividerImpactCamera(RolloverCamera):
    template_names = ("tilted-truck.png", "divider-contact.png")
    template_scales = (0.95, 1.0, 1.05)
    search_area = (250, 15, 690, 365)
    vehicle_class = (7, "truck")
    trigger_reason = "confirmed_divider_impact"
    max_center_step = 24
    evidence_template = None
