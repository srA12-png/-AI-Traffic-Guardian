"""Merge supported collision edges into incidents; never add nearby bystanders."""
import numpy as np


class IncidentRegistry:
    def __init__(self, fps):
        self.fps = fps
        self.events = []

    def add(self, event):
        ids = {o.track_id for o in event.participants}
        for previous in reversed(self.events):
            age = (event.frame_idx-previous.frame_idx)/self.fps
            common = ids & {o.track_id for o in previous.participants}
            scale = max(o.size for o in previous.participants)
            distance = np.linalg.norm(np.subtract(event.collision_center,previous.collision_center))
            if common and 0 <= age <= 2. and distance < 2*scale:
                known = {o.track_id for o in previous.participants}
                previous.extra_objects.extend(o for o in event.participants if o.track_id not in known)
                previous.count_uncertain |= event.count_uncertain
                previous.confirmed_frame = max(previous.confirmed_frame,event.confirmed_frame)
                previous.max_deceleration = max(previous.max_deceleration,event.max_deceleration)
                previous.evidence['velocity_change'] = max(previous.evidence.get('velocity_change',0),event.evidence.get('velocity_change',0))
                if event.accident_type == 'rollover' or event.evidence.get('rollover'):
                    previous.evidence['rollover'] = True
                    previous.evidence['rollover_confirmation_frame'] = event.confirmed_frame
                if previous.vehicle_count>=3:
                    previous.accident_type='multi_vehicle_collision'
                return False
            if common and 0<=age<=10. and distance<scale:
                return False
        self.events.append(event)
        return True
