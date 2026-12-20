"""Per-video trajectories in seconds and vehicle-size-normalized image units."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class TrackInfo:
    track_id: int
    center: tuple
    speed: float
    deceleration: float
    direction_change: float
    history: list
    bbox_area: float
    bbox_aspect_ratio: float
    bbox_area_change: float
    aspect_ratio_change: float
    max_speed_seen: float
    speed_ratio: float
    velocity: tuple = (0., 0.)
    age_sec: float = 0.


class TrajectoryTracker:
    def __init__(self, config, fps=30.):
        self.fps = fps
        self.history_seconds = config.get('history_seconds', 2.)
        self.tracks = {}
        self.max_speeds = {}

    def update(self, track_id, bbox, frame_idx, camera_shift=(0., 0.)):
        b = np.array(bbox, dtype=float)
        center = (b[:2] + b[2:]) / 2 - camera_shift
        size = max(1., np.linalg.norm(b[2:] - b[:2]))
        area = max(1., np.prod(b[2:]-b[:2]))
        aspect = (b[2]-b[0]) / max(1., b[3]-b[1])
        history = self.tracks.setdefault(track_id, [])
        if history:
            gap = (frame_idx-history[-1][0]) / self.fps
            jump = np.linalg.norm(center-history[-1][1]) / size
            if gap > .6 or jump > max(.8, gap * 8):
                history.clear()
                self.max_speeds.pop(track_id, None)
        history.append((frame_idx, center, size, area, aspect))
        self.tracks[track_id] = [p for p in history if frame_idx-p[0] <= self.fps*self.history_seconds]

    def get_track_info(self, tid):
        h = self.tracks.get(tid)
        if not h:
            return None
        velocities = []
        for a, b in zip(h, h[1:]):
            dt = (b[0]-a[0]) / self.fps
            if dt > 0:
                velocities.append((b[0], (b[1]-a[1]) / ((a[2]+b[2])/2) / dt))
        now = h[-1][0]
        recent = [v for f, v in velocities if now-f <= .12*self.fps]
        earlier = [v for f, v in velocities if .2*self.fps <= now-f <= .5*self.fps]
        v = np.median(recent, axis=0) if recent else np.zeros(2)
        old = np.median(earlier, axis=0) if earlier else v
        speed, before = float(np.linalg.norm(v)), float(np.linalg.norm(old))
        direction = math.degrees(math.acos(float(np.clip(np.dot(v, old)/max(1e-9,speed*before),-1,1)))) if min(speed,before)>.15 else 0.
        deceleration = (before-speed) / .3 if earlier else 0.
        peak = self.max_speeds[tid] = max(self.max_speeds.get(tid,0),speed)
        old_area, old_aspect = np.median([p[3] for p in h]), np.median([p[4] for p in h])
        return TrackInfo(tid,tuple(h[-1][1]),speed,deceleration,direction,[tuple(p[1]) for p in h],
                         h[-1][3],h[-1][4],abs(h[-1][3]/old_area-1),abs(h[-1][4]/old_aspect-1),
                         peak,speed/peak if peak else 1.,tuple(v),(h[-1][0]-h[0][0])/self.fps)

    def cleanup_stale_tracks(self, current_frame, max_age=None):
        max_age = max_age or self.fps*2
        for tid in list(self.tracks):
            if current_frame-self.tracks[tid][-1][0] > max_age:
                del self.tracks[tid]
                self.max_speeds.pop(tid,None)
