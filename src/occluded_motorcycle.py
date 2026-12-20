"""Experimental impact corroboration when a motorcycle track breaks at contact."""
from collections import deque
from math import hypot

from src.collision_detector import CollisionDetector, CollisionEvent


def coverage(box, region):
    width = max(0, min(box[2], region[2]) - max(box[0], region[0]))
    height = max(0, min(box[3], region[3]) - max(box[1], region[1]))
    return width * height / max(1, (box[2]-box[0])*(box[3]-box[1]))


class OccludedMotorcycle:
    def __init__(self, fps):
        self.fps = fps
        self.history = deque()
        self.pending = {}
        self.reported = False

    def update(self, frame, objects, regions, unstable=False):
        if self.reported:
            return None
        active = {obj.track_id: obj for obj in objects}
        while self.history and frame-self.history[0][0] > .45*self.fps:
            self.history.popleft()
        boxes = [r["bbox"] for r in regions if r["class_id"] == 0 and r["confidence"] >= .45]
        for pair, (start, bike, vehicle, votes) in list(self.pending.items()):
            if frame-start > 1.1*self.fps or vehicle.track_id not in active:
                del self.pending[pair]
                continue
            current = active[vehicle.track_id]
            for fallen in objects:
                x, y, right, bottom = fallen.bbox
                if (bike.track_id in active or frame-start < .30*self.fps or
                        fallen.cls != 3 or fallen.track_id == bike.track_id or
                        right-x < 1.55*(bottom-y) or
                        hypot(fallen.center[0]-current.center[0], fallen.center[1]-current.center[1]) > current.size or
                        not any(coverage(fallen.bbox, box) >= .6 and coverage(current.bbox, box) >= .35 for box in boxes)):
                    continue
                votes.append(frame)
                if len(votes) >= 3 and frame-votes[0] >= .12*self.fps:
                    self.reported = True
                    return CollisionEvent(bike, vehicle, CollisionDetector.compute_iou(bike.bbox, vehicle.bbox),
                        CollisionDetector.compute_distance(bike.center, vehicle.center), 0, start, bike.center,
                        "moving_motorcycle_contact_track_loss_and_fallen_pose", "collision_unspecified",
                        dict(approach=True, contact=True, local_visual_response=True,
                             motorcycle_reappearance_frames=len(votes)), confirmed_frame=frame)
        if not unstable:
            for bike in objects:
                x, y, right, bottom = bike.bbox
                if bike.cls != 3 or bike.speed < .65 or right-x > 1.15*(bottom-y):
                    continue
                for vehicle in objects:
                    pair = (bike.track_id, vehicle.track_id)
                    if (vehicle.cls not in {2, 5, 7} or vehicle.speed < .5 or pair in self.pending or
                            CollisionDetector.compute_iou(bike.bbox, vehicle.bbox) < .025):
                        continue
                    distance = CollisionDetector.compute_distance(bike.center, vehicle.center)
                    approaching = any(frame-earlier >= .12*self.fps and pair[0] in tracks and pair[1] in tracks
                                      and CollisionDetector.compute_distance(tracks[pair[0]].center, tracks[pair[1]].center)
                                      - distance >= .2*bike.size for earlier, tracks in self.history)
                    if approaching:
                        self.pending[pair] = (frame, bike, vehicle, [])
        self.history.append((frame, active))
        return None
