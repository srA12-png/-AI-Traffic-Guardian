"""Offline region-first detector. Production CCAI does not import this module."""
from collections import defaultdict, deque
import math

from src.collision_detector import CollisionDetector, CollisionEvent
from tools.lost_vehicle_rollover import LostVehicleRollover


class RegionFirstDetector(CollisionDetector):
    def __init__(self, config, fps, predictions):
        super().__init__(config, fps)
        self.predictions = predictions
        self.lost_rollover = LostVehicleRollover(fps)
        self.support = defaultdict(deque)
        self.reported_pairs = {}
        self.static_candidates = {}

    def detect_collisions(self, objects, frame_idx=0, frame=None):
        now = frame_idx
        region_decisions = []
        vehicles = [obj for obj in objects if obj.cls != 0]
        if self.camera_unstable:
            self.support.clear()
        elif now in self.predictions:
            for region in self.predictions[now]:
                if region["class_id"] != 0:
                    continue
                decision = dict(path="model_region", bbox=region["bbox"], confidence=region["confidence"],
                                visible_vehicles=len(vehicles), status="below_confidence")
                if self.diagnostics_enabled:
                    region_decisions.append(decision)
                if region["confidence"] < .25:
                    continue
                matches = sorted(((self.compute_iou(region["bbox"], obj.bbox), obj)
                                  for obj in vehicles), key=lambda pair: -pair[0])
                decision.update(best_iou=matches[0][0] if matches else 0., status="no_local_vehicle_match")
                if not matches or matches[0][0] < .25:
                    continue
                overlap, obj = matches[0]
                if len(matches) > 1 and overlap - matches[1][0] < .10:
                    decision["status"] = "ambiguous_vehicle_match"
                    continue
                samples = self.support[obj.track_id]
                decision.update(track=obj.track_id, status="associated", temporal_samples=len(samples)+1)
                if not samples or samples[-1][0] != now:
                    samples.append((now, region))

        for tid in list(self.support):
            samples = self.support[tid]
            while samples and now - samples[0][0] > .9*self.fps:
                samples.popleft()
            if not samples:
                del self.support[tid]

        events = super().detect_collisions(objects, now, frame)
        self.decisions.extend(region_decisions)
        accepted = []
        for event in events:
            # Person contact requires independently localized evidence on the vehicle.
            # A person never inherits a region from a nearby wreck.
            if any(obj.cls == 0 for obj in event.participants):
                if not any(self._persistent(obj.track_id) for obj in event.participants if obj.cls != 0):
                    continue
            accepted.append(event)
            self.reported_pairs[tuple(sorted(obj.track_id for obj in event.participants))] = now

        for obj in vehicles:
            tid = obj.track_id
            if not self._persistent(tid) or self.camera_unstable:
                continue
            first, _ = self.support[tid][0]
            before = self._velocity(tid, first-.6*self.fps, first-.08*self.fps)
            after = self._velocity(tid, now-.24*self.fps, now)
            changed, delta, direction = self._changed(before, after)
            visual, local_delta = self._visual_change(tid, first, now)
            self.record_decision("region_impact", "motion_gate", track=tid,
                                 before_available=before is not None, after_available=after is not None,
                                 trajectory_change=changed, velocity_delta=delta, local_flow=visual,
                                 optical_flow_delta=local_delta, samples=len(self.support[tid]))
            if not changed or not visual or math.hypot(*before) < .6:
                if obj.speed < .2:
                    self.static_candidates[tid] = dict(frame=now, bbox=obj.bbox,
                        status="persistent_stationary_region_pose_unverified")
                continue
            # Nearby historical tracks can provide impact-time association
            # even when the current frame no longer contains the other vehicle.
            partners = [track[-1][1] for track in self.history.values()
                        if track and now-track[-1][0] <= self.fps]
            for other in partners:
                if other.cls == 0:
                    continue
                if other.track_id == tid:
                    continue
                pair = tuple(sorted((tid, other.track_id)))
                if now-self.reported_pairs.get(pair, -math.inf) < 3*self.fps:
                    continue
                at_contact = self._segment(other.track_id, first, first)
                primary = self._segment(tid, first, first)
                if not at_contact or not primary:
                    continue
                partner, vehicle = at_contact[0], primary[0]
                if self.compute_iou(partner.bbox, vehicle.bbox) < .06:
                    continue
                region = self.support[tid][0][1]["bbox"]
                if self.compute_iou(region, partner.bbox) < .1:
                    continue
                pre = self._velocity(other.track_id, first-.6*self.fps, first-.08*self.fps)
                post = self._velocity(other.track_id, now-.24*self.fps, now)
                partner_changed, partner_delta, _ = self._changed(pre, post)
                partner_visual, _ = self._visual_change(other.track_id, first, now)
                earlier_primary = self._segment(tid, first-.6*self.fps, first-.2*self.fps)
                earlier_partner = self._segment(other.track_id, first-.6*self.fps, first-.2*self.fps)
                approaching = bool(earlier_primary and earlier_partner and
                    self.compute_distance(earlier_primary[-1].center, earlier_partner[-1].center)
                    - self.compute_distance(vehicle.center, partner.center) > .25*min(vehicle.size, partner.size))
                one_sided = (approaching and len(self.support[tid]) >= 4 and
                             local_delta >= .9 and (direction >= 40 or delta >= 1.2))
                self.record_decision("region_contact", "accepted" if one_sided or (partner_changed and partner_visual)
                                     else "insufficient_partner_or_impact_evidence", tracks=pair,
                                     partner_visible=any(o.track_id == other.track_id for o in vehicles),
                                     approaching=approaching, one_sided=one_sided)
                if not one_sided and not (partner_changed and partner_visual):
                    continue
                center = tuple((a+b)/2 for a,b in zip(vehicle.center,partner.center))
                accepted.append(CollisionEvent(vehicle, partner, self.compute_iou(vehicle.bbox,partner.bbox),
                    self.compute_distance(vehicle.center,partner.center), 0., first, center,
                    "persistent_model_region_and_contact_response", "collision_unspecified",
                    dict(local_visual_response=True, velocity_change=max(delta,partner_delta),
                         model_samples=len(self.support[tid])), confirmed_frame=now))
                self.reported_pairs[pair] = now
                break
        if frame is not None:
            recovered = self.lost_rollover.update(frame, now, vehicles,
                                                  self.predictions.get(now, ()), self.camera_unstable)
            if recovered and not any(e.accident_type == "rollover" for e in accepted):
                accepted.append(recovered)
        return accepted

    def _persistent(self, tid):
        samples = self.support.get(tid, ())
        return len(samples) >= 3 and samples[-1][0]-samples[0][0] >= .2*self.fps
