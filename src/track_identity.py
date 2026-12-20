"""Conservative short-gap identity repair using appearance and predicted location."""
import cv2
import numpy as np

from src.collision_detector import CollisionDetector


class TrackIdentity:
    def __init__(self, fps):
        self.fps = fps
        self.aliases = {}
        self.memory = {}

    @staticmethod
    def _appearance(frame, box):
        h,w=frame.shape[:2]
        x1,y1,x2,y2=map(int,box)
        crop=frame[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]
        if crop.size==0:
            return None
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([hsv],[0,1],None,[12,8],[0,180,0,256])
        return cv2.normalize(hist,hist).flatten()

    def update(self, result, frame, index):
        current={self.aliases.get(t,t) for t in result.track_ids}
        used=set()
        for i,(raw,box,cls) in enumerate(zip(result.track_ids,result.boxes,result.classes)):
            tid=self.aliases.get(raw,raw)
            b=np.array(box)
            appearance=self._appearance(frame,box)
            if tid not in self.memory:
                matches=[]
                for old,m in self.memory.items():
                    gap=(index-m['frame'])/self.fps
                    if old in current or old in used or not 0<gap<=.5:
                        continue
                    if (cls==0)!=(m['cls']==0) or (cls in {1,3})!=(m['cls'] in {1,3}):
                        continue
                    predicted=m['box']+np.tile(m['velocity']*gap,2)
                    overlap=CollisionDetector.compute_iou(predicted,box)
                    if overlap<.3 or appearance is None or m['appearance'] is None:
                        continue
                    difference=cv2.compareHist(m['appearance'],appearance,cv2.HISTCMP_BHATTACHARYYA)
                    if difference<.3:
                        matches.append((overlap-difference,old))
                matches.sort(reverse=True)
                if matches and (len(matches)==1 or matches[0][0]-matches[1][0]>.15):
                    tid=matches[0][1]
                    self.aliases[raw]=tid
            old=self.memory.get(tid)
            velocity=np.zeros(2)
            if old and index>old['frame']:
                velocity=((b[:2]+b[2:]-old['box'][:2]-old['box'][2:])/2)/((index-old['frame'])/self.fps)
                velocity=.5*old['velocity']+.5*velocity
            self.memory[tid]=dict(frame=index,box=b,cls=cls,appearance=appearance,velocity=velocity)
            result.track_ids[i]=tid
            used.add(tid)
        self.memory={k:v for k,v in self.memory.items() if index-v['frame']<2*self.fps}
        self.aliases={k:v for k,v in self.aliases.items() if v in self.memory}
        return result
