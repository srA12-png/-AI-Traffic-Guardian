"""Crowd context from video timestamps, associated only with confirmed incidents."""
from collections import deque
from dataclasses import dataclass
import math


@dataclass
class CrowdResult:
    person_count: int
    persons_in_zone: int
    density_level: str
    accumulation_rate: float
    gathering: bool = False


class CrowdAnalyzer:
    def __init__(self, config):
        self.history=deque()
        self.radius_px=config.get('radius_px',200.)

    def observe(self, timestamp, person_boxes, person_ids=None):
        seen=set(); boxes=[]
        for index,box in enumerate(person_boxes):
            tid=person_ids[index] if person_ids is not None else index
            if tid not in seen: 
                seen.add(tid); boxes.append(list(box))
        self.history.append((timestamp,boxes))
        while self.history and timestamp-self.history[0][0]>8.:
            self.history.popleft()

    def analyze(self, person_boxes, collision_center, frame_shape=None, *, timestamp=0., radius=None):
        radius=radius or self.radius_px
        def count(boxes):
            return sum(math.hypot((b[0]+b[2])/2-collision_center[0],(b[1]+b[3])/2-collision_center[1])<=radius for b in boxes)
        nearby=count(person_boxes)
        before=[(t,b) for t,b in self.history if timestamp-3.<=t<timestamp-.2]
        after=[(t,b) for t,b in self.history if timestamp<=t<=timestamp+2.]
        if after:
            nearby=count(after[-1][1]); person_boxes=after[-1][1]
        accumulation=0.
        gathering=False
        if before and after:
            dt=after[-1][0]-before[0][0]
            increase=nearby-count(before[0][1])
            accumulation=increase/dt if dt>0 else 0.
            gathering=increase>=3 and nearby>=3
        return CrowdResult(len(person_boxes),nearby,'HIGH' if nearby>=6 else 'MODERATE' if nearby>=3 else 'LOW',accumulation,gathering)
