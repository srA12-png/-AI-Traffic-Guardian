"""Camera-compensated optical flow. Values are image motion, not physical speeds."""
from dataclasses import dataclass, replace
import math
import cv2
import numpy as np

@dataclass
class LocalMotion:
    velocity: tuple = (0.0, 0.0)  # object sizes / second
    rotation: float = 0.0       # degrees since previous observation
    quality: float = 0.0       # RANSAC inlier fraction, not accident probability
    residual: float = 0.0
    points: int = 0
    dt: float = 0.0


class MotionEvidence:
    def __init__(self, fps, max_width=640, sample_hz=12):
        self.fps = fps
        self.max_width = max_width
        self.interval = max(1, round(fps / sample_hz))
        self.previous = None
        self.boxes = {}
        self.index = 0
        self.camera_shift = np.zeros(2)
        self.scene_cut = False
        self.camera_unstable = False
        self.observations = {}
        self.sampled = False
        self.objects = {}
        self.last_seen = {}
        self.propagated = {}

    @staticmethod
    def _flow(old, new, mask, count=80):
        pts = cv2.goodFeaturesToTrack(old, count, .02, 4, mask=mask, blockSize=5)
        if pts is None or len(pts) < 6:
            return None
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(old, new, pts, None, winSize=(21, 21), maxLevel=3)
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(new, old, nxt, None, winSize=(21, 21), maxLevel=3)
        good = (status.ravel() == 1) & (back_status.ravel() == 1)
        good &= np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.5
        if good.sum() < 6:
            return None
        return pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]

    def update(self, frame, objects, index):
        self.scene_cut = False
        self.sampled = False
        self.observations = {}
        if self.previous is not None and index - self.index < self.interval:
            return self.observations
        self.sampled = True
        self.propagated = {}
        scale = min(1., self.max_width / frame.shape[1])
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        boxes = {obj.track_id: np.array(obj.bbox) * scale for obj in objects}
        current = {obj.track_id: obj for obj in objects}
        self.last_seen.update({tid:index for tid in current})
        if self.previous is not None:
            dt = (index - self.index) / self.fps
            mask = np.full_like(gray, 255)
            for b in self.boxes.values():
                x1, y1, x2, y2 = np.rint(b).astype(int)
                cv2.rectangle(mask, (x1-6, y1-6), (x2+6, y2+6), 0, -1)
            flow = self._flow(self.previous, gray, mask, 180)
            camera = np.array([[1., 0., 0.], [0., 1., 0.]])
            camera_quality = 0.
            if flow is not None:
                fit, inliers = cv2.estimateAffinePartial2D(*flow, method=cv2.RANSAC, ransacReprojThreshold=2.)
                if fit is not None:
                    camera_quality = float(inliers.mean())
                    if camera_quality > .65:
                        camera = fit
            aligned = cv2.warpAffine(self.previous, camera, gray.shape[::-1])
            change = float(np.median(cv2.absdiff(aligned, gray)))
            self.scene_cut = change > 35 and camera_quality < .5
            angle = math.degrees(math.atan2(camera[1, 0], camera[0, 0]))
            self.camera_unstable = bool(abs(angle) > 1.5 or np.linalg.norm(camera[:, 2]) > .025 * np.hypot(*gray.shape))
            if not self.scene_cut:
                self.camera_shift += camera[:, 2] / scale
                for tid, box in self.boxes.items():
                    missing = tid not in boxes
                    if missing and (index-self.last_seen.get(tid,0) > .8*self.fps
                                    or tid not in self.objects or self.objects[tid].cls == 0):
                        continue
                    mask = np.zeros_like(gray)
                    x1, y1, x2, y2 = np.rint(box).astype(int)
                    pad = max(1, int(min(x2-x1, y2-y1) * .08))
                    cv2.rectangle(mask, (x1+pad, y1+pad), (x2-pad, y2-pad), 255, -1)
                    local = self._flow(self.previous, gray, mask, 64)
                    if local is None:
                        continue
                    old, new = local
                    expected = cv2.transform(old[None], camera)[0]
                    corrected = new - expected
                    moving = np.linalg.norm(corrected, axis=1) > .7
                    if moving.sum() >= 8:
                        old, new, expected, corrected = (a[moving] for a in (old, new, expected, corrected))
                    size = max(8., math.hypot(x2-x1, y2-y1))
                    velocity = np.median(corrected, axis=0) / size / dt
                    fit, inliers = cv2.estimateAffinePartial2D(expected, new, method=cv2.RANSAC, ransacReprojThreshold=2.)
                    if fit is None:
                        continue
                    rotation = math.degrees(math.atan2(fit[1, 0], fit[0, 0]))
                    residual = np.median(np.linalg.norm(new-cv2.transform(expected[None], fit)[0], axis=1)) / size
                    self.observations[tid] = LocalMotion(tuple(float(v) for v in velocity), rotation,
                                                         float(inliers.mean()), float(residual), len(old), dt)
                    if missing and len(old)>=10 and inliers.mean()>=.7 and residual<.04:
                        transform = np.vstack((fit,[0,0,1])) @ np.vstack((camera,[0,0,1]))
                        corners=np.array([[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]],dtype=np.float32)
                        points=cv2.transform(corners,transform[:2])[0]
                        predicted=np.r_[points.min(axis=0),points.max(axis=0)]
                        old_area=max(1.,(x2-x1)*(y2-y1))
                        area=np.prod(predicted[2:]-predicted[:2])
                        if .6<area/old_area<1.6:
                            b=(predicted/scale).tolist()
                            ghost=replace(self.objects[tid],bbox=b,center=tuple((np.array(b[:2])+b[2:])/2))
                            self.propagated[tid]=ghost
                            boxes[tid]=predicted
                            current[tid]=ghost
            else:
                self.camera_shift[:] = 0
                current = {}
                boxes = {}
                self.last_seen.clear()
        self.previous, self.boxes, self.index = gray, boxes, index
        self.objects=current
        self.last_seen={k:v for k,v in self.last_seen.items() if index-v<=self.fps*2}
        return self.observations
