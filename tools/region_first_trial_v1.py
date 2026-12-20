"""Offline region-first detector. Production CCAI does not import this module."""
from collections import defaultdict, deque
import math

from src.collision_detector import CollisionDetector, CollisionEvent


class RegionFirstDetector(CollisionDetector):
    def __init__(self, config, fps, predictions):
        super().__init__(config, fps)
        self.predictions = predictions
        self.support = defaultdict(deque)
        self.reported = set()
        self.static_candidates = {}

    def detect_collisions(self, objects, frame_idx=0, frame=None):
        now = frame_idx
        vehicles = [obj for obj in objects if obj.cls != 0]
        if self.camera_unstable:
            self.support.clear()
        elif now in self.predictions:
            for region in self.predictions[now]:
                if region["class_id"] != 0 or region["confidence"] < .25:
                    continue
                matches = sorted(((self.compute_iou(region["bbox"], obj.bbox), obj)
                                  for obj in vehicles), key=lambda pair: -pair[0])
                if not matches or matches[0][0] < .25:
                    continue
                overlap, obj = matches[0]
                if len(matches) > 1 and overlap - matches[1][0] < .10:
                    continue
                samples = self.support[obj.track_id]
                if not samples or samples[-1][0] != now:
                    samples.append((now, region))

        for tid in list(self.support):
            samples = self.support[tid]
            while samples and now - samples[0][0] > .9*self.fps:
                samples.popleft()
            if not samples:
                del self.support[tid]

        events = super().detect_collisions(objects, now, frame)
        accepted = []
        for event in events:
            # Person contact requires independently localized evidence on the vehicle.
            # A person never inherits a region from a nearby wreck.
            if any(obj.cls == 0 for obj in event.participants):
                if not any(self._persistent(obj.track_id) for obj in event.participants if obj.cls != 0):
                    continue
            if any(obj.track_id in self.reported for obj in event.participants):
                continue
            accepted.append(event)
            self.reported.update(obj.track_id for obj in event.participants)

        for obj in vehicles:
            tid = obj.track_id
            if tid in self.reported or not self._persistent(tid) or self.camera_unstable:
                continue
            first, _ = self.support[tid][0]
            before = self._velocity(tid, first-.6*self.fps, first-.08*self.fps)
            after = self._velocity(tid, now-.24*self.fps, now)
            changed, delta, direction = self._changed(before, after)
            visual, local_delta = self._visual_change(tid, first, now)
            if not changed or not visual or math.hypot(*before) < .6:
                if obj.speed < .2:
                    self.static_candidates[tid] = dict(frame=now, bbox=obj.bbox,
                        status="persistent_stationary_region_pose_unverified")
                continue
            # Association supports only this track. Missing participants remain uncertain.
            center = ((obj.bbox[0]+obj.bbox[2])/2, (obj.bbox[1]+obj.bbox[3])/2)
            accepted.append(CollisionEvent(obj, self._environment(), 0., 0., obj.deceleration,
                now, center, "persistent_model_region_and_local_motion", "collision_unspecified",
                dict(local_visual_response=True, velocity_change=delta,
                     rotation_after_contact=direction, optical_flow_change=local_delta,
                     model_samples=len(self.support[tid])), count_uncertain=True,
                confirmed_frame=now))
            self.reported.add(tid)
        return accepted

    def _persistent(self, tid):
        samples = self.support.get(tid, ())
        return len(samples) >= 3 and samples[-1][0]-samples[0][0] >= .2*self.fps
