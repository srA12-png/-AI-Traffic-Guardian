"""Experimental recovery of a moving vehicle that disappears during an impact."""
from collections import deque
from dataclasses import replace
import math

from src.collision_detector import CollisionDetector, CollisionEvent
from src.motion_evidence import MotionEvidence


class LostVehicleRollover:
    def __init__(self, fps):
        self.fps = fps
        self.motion = MotionEvidence(fps)
        self.recent = {}
        self.pending = None
        self.used = set()

    def update(self, frame, index, vehicles, regions, camera_unstable=False):
        if camera_unstable:
            self.pending = None
            self.recent.clear()
            self.motion = MotionEvidence(self.fps)
            return None
        self.recent = {tid: value for tid, value in self.recent.items()
                       if index-value[0] <= .5*self.fps}
        for obj in vehicles:
            if obj.cls in (2, 5, 7) and obj.speed >= .55:
                self.recent[obj.track_id] = (index, obj)
        boxes = [r["bbox"] for r in regions if r["class_id"] == 0 and r["confidence"] >= .30]
        active = {o.track_id for o in vehicles}
        if self.pending is None:
            matches = [(CollisionDetector.compute_iou(obj.bbox, box), obj, box)
                       for tid, (_, obj) in self.recent.items() if tid not in active and tid not in self.used
                       for box in boxes]
            overlap, obj, box = max(matches, key=lambda item: item[0], default=(0, None, None))
            if overlap < .28:
                return None
            self.pending = dict(obj=obj, box=box, start=index, last=index, votes=1, turns=deque())
            self.motion = MotionEvidence(self.fps)
        p = self.pending
        if index-p["start"] > 1.65*self.fps or index-p["last"] > .42*self.fps:
            self.pending = None
            return None
        if index != p["start"] and boxes:
            box = max(boxes, key=lambda b: CollisionDetector.compute_iou(p["box"], b))
            if CollisionDetector.compute_iou(p["box"], box) >= .35:
                p.update(box=box,last=index,votes=p["votes"]+1)
        obj = replace(p["obj"], bbox=p["box"])
        motion = self.motion.update(frame, [obj], index).get(obj.track_id)
        if self.motion.scene_cut or self.motion.camera_unstable:
            self.pending = None
            return None
        if motion and motion.points >= 12 and motion.quality >= .35 and motion.residual <= .035:
            if math.hypot(*motion.velocity) >= .30 and abs(motion.rotation) >= 3:
                p["turns"].append(motion.rotation)
        turns = p["turns"]
        angle = sum(turns)
        if p["votes"] < 5 or len(turns) < 5 or abs(angle) < 30 or abs(angle) < .85*sum(map(abs,turns)):
            return None
        self.pending = None
        self.used.add(obj.track_id)
        x,y,u,v = obj.bbox
        center = ((x+u)/2,(y+v)/2)
        # The missing track supplies identity, but its COCO subtype can be
        # wrong under occlusion. Preserve the original prediction as evidence.
        source_class = obj.class_name
        obj = replace(obj, center=center, class_name="vehicle")
        return CollisionEvent(obj, CollisionDetector._environment(), 0., 0., 0., index, center,
            "lost_vehicle_persistent_region_coherent_rotation", "rollover",
            dict(local_rotation_degrees=angle, model_samples=p["votes"], vehicle_track_lost=True,
                 pre_impact_detector_class=source_class),
            count_uncertain=True, confirmed_frame=index)
