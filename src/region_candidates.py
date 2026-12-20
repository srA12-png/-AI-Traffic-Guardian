"""Experimental region candidates, independent of contact rules."""
from collections import deque
import numpy as np
from src.collision_detector import CollisionDetector, CollisionEvent


class RegionCandidates:
    def __init__(self, fps):
        self.fps = fps
        self.history = deque()
        self.decisions = []

    def update(self, frame, objects, regions, observations, unstable):
        self.decisions = []
        if unstable:
            self.history.clear()
            return []
        self.history.append((frame, objects, regions))
        while self.history and frame-self.history[0][0] > self.fps:
            self.history.popleft()
        events = []
        for region in regions:
            box = region["bbox"]
            matching = [(f, obs, r) for f, obs, regs in self.history for r in regs
                        if CollisionDetector.compute_iou(box, r["bbox"]) > .35]
            if len({f for f, _, _ in matching}) < 4 or matching[-1][0]-matching[0][0] < .25*self.fps:
                self.decisions.append({"reason": "insufficient_region_persistence", "confidence": region["confidence"]})
                continue
            participants = []
            for obj in objects:
                if obj.cls not in (1, 2, 3, 5, 7):
                    continue
                if CollisionDetector.compute_iou(obj.bbox, box) < .25:
                    continue
                motion = observations.get(obj.track_id)
                if motion is None or motion.quality < .65:
                    continue
                if obj.max_speed_seen < .75 or obj.deceleration < 1 or obj.direction_change < 30:
                    continue
                participants.append(obj)
            if not participants:
                self.decisions.append({"reason": "no_localized_abnormal_vehicle_motion", "confidence": region["confidence"]})
                continue
            a = participants[0]
            b = participants[1] if len(participants) > 1 else CollisionDetector._environment()
            center = tuple(np.mean([p.center for p in participants], axis=0))
            events.append(CollisionEvent(a, b, 0, 0, max(p.deceleration for p in participants),
                frame, center, "persistent_accident_region_and_motion",
                "collision_unspecified" if len(participants)>1 else "single_vehicle_crash",
                dict(local_visual_response=True, velocity_change=max(p.deceleration for p in participants)),
                extra_objects=participants[2:], count_uncertain=True, confirmed_frame=frame))
        return events
