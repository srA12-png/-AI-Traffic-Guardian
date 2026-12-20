"""Offline candidate for a moving car whose pose changes abruptly near contact."""
from collections import deque
from typing import NamedTuple

from src.collision_detector import CollisionDetector
from src.occluded_motorcycle import coverage


class Candidate(NamedTuple):
    frame: int
    vehicle: object
    confirmation_frame: int


class RolloverPoseTrial:
    def __init__(self, fps):
        self.fps = fps
        self.recent = deque()
        self.pending = {}
        self.reported = set()

    def update(self, frame, objects, regions, *, cut=False, unstable=False):
        if cut or unstable:
            self.recent.clear()
            self.pending.clear()
            return []
        while self.recent and frame-self.recent[0][0] > .5*self.fps:
            self.recent.popleft()
        self.pending = {tid: v for tid, v in self.pending.items() if frame-v[0] <= .6*self.fps}
        cars = [o for o in objects if o.cls in (2, 5, 7)]
        candidates = []
        for car in cars:
            if car.track_id in self.reported or car.aspect_ratio_change < .45 or car.speed < 1.:
                continue
            if car.track_id not in self.pending:
                had_contact = any(
                    a.track_id == car.track_id and a.aspect_ratio_change < .2 and a.speed >= 1.
                    and any(b.track_id != a.track_id and b.speed >= .5
                            and CollisionDetector.compute_iou(a.bbox, b.bbox) >= .09 for b in tracks)
                    for _, tracks in self.recent for a in tracks
                )
                if not had_contact:
                    continue
                self.pending[car.track_id] = (frame, car, [])
            start, vehicle, votes = self.pending[car.track_id]
            if any(r["class_id"] == 0 and r["confidence"] >= .23
                   and coverage(car.bbox, r["bbox"]) >= .65 for r in regions):
                votes.append(frame)
            if len(votes) >= 2 and votes[-1]-votes[0] >= .12*self.fps:
                candidates.append(Candidate(start, vehicle, frame))
                self.reported.add(car.track_id)
        self.recent.append((frame, cars))
        return candidates
