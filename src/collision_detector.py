"""Temporal accident hypotheses supported by trajectories and local optical flow.

No camera templates, filenames, vehicle IDs, or impact times are encoded here.
COCO detections provide objects, not accident classifications.
"""
from dataclasses import dataclass, field, replace
from collections import Counter, deque
import math
import numpy as np


@dataclass
class TrackedObject:
    track_id: int
    cls: int
    class_name: str
    bbox: list
    center: tuple
    speed: float
    deceleration: float
    direction_change: float
    bbox_area_change: float = 0.
    aspect_ratio_change: float = 0.
    max_speed_seen: float = 0.
    speed_ratio: float = 1.
    velocity: tuple = (0., 0.)
    age_sec: float = 0.

    @property
    def size(self):
        return max(1., math.hypot(self.bbox[2]-self.bbox[0], self.bbox[3]-self.bbox[1]))


@dataclass
class CollisionEvent:
    object_a: TrackedObject
    object_b: TrackedObject
    iou: float
    distance: float
    max_deceleration: float
    frame_idx: int
    collision_center: tuple
    trigger_reason: str = ''
    accident_type: str = 'collision_unspecified'
    evidence: dict = field(default_factory=dict)
    extra_objects: list = field(default_factory=list)
    count_uncertain: bool = False
    confirmed_frame: int = 0

    @property
    def participants(self):
        return list({o.track_id:o for o in [self.object_a,self.object_b,*self.extra_objects]
                     if o.track_id >= 0}.values())

    @property
    def vehicle_count(self):
        return sum(o.class_name != 'person' for o in self.participants)

    @property
    def region(self):
        boxes = np.array([o.bbox for o in self.participants])
        return [float(boxes[:,0].min()),float(boxes[:,1].min()),
                float(boxes[:,2].max()),float(boxes[:,3].max())]


class CollisionDetector:
    def __init__(self, config, fps=30.):
        self.fps = fps
        self.history = {}
        self.visual = {}
        self.contacts = {}
        self.rollovers = {}
        self.recent_alerts = {}
        self.min_overlap = config.get('contact_overlap', .015)
        self.post_seconds = config.get('post_seconds', .65)
        self.pre_seconds = config.get('pre_seconds', .6)
        self.observations = {}
        self.camera_unstable = False
        self.diagnostics_enabled = False
        self.decisions = []

    def record_decision(self, path, status, **evidence):
        if self.diagnostics_enabled:
            self.decisions.append(dict(path=path, status=status, **evidence))

    @staticmethod
    def compute_iou(a, b):
        inter = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-inter
        return inter/union if union > 0 else 0.

    @staticmethod
    def compute_distance(a,b):
        return float(np.linalg.norm(np.subtract(a,b)))

    @staticmethod
    def _environment():
        return TrackedObject(-1,-1,'environment',[],(0,0),0,0,0)

    def _segment(self, tid, start, end):
        return [o for f,o in self.history.get(tid,[]) if start <= f <= end]

    def _velocity(self, tid, start, end):
        seq = [(f,o) for f,o in self.history.get(tid,[]) if start <= f <= end]
        if len(seq) < 3 or seq[-1][0]-seq[0][0] < .08*self.fps:
            return None
        vectors = [(np.subtract(b.center,a.center)/((a.size+b.size)/2)/((fb-fa)/self.fps))
                   for (fa,a),(fb,b) in zip(seq,seq[1:]) if fb>fa]
        return np.median(vectors,axis=0)

    def _changed(self, before, after):
        if before is None or after is None:
            return False,0.,0.
        s0,s1 = np.linalg.norm(before),np.linalg.norm(after)
        delta = float(np.linalg.norm(after-before))
        angle = math.degrees(math.acos(float(np.clip(np.dot(before,after)/max(1e-8,s0*s1),-1,1)))) if min(s0,s1)>.1 else 0.
        changed = (max(s0,s1) > .35 and delta > .45 and
                   (angle > 30 or abs(s1-s0) > max(.45,.4*s0)))
        return bool(changed),delta,angle

    def _visual_change(self, tid, contact, now):
        seq = self.visual.get(tid, [])
        pre = [m for f,m in seq if contact-.5*self.fps <= f < contact-.06*self.fps and m.quality >= .55]
        post = [m for f,m in seq if contact <= f <= now and m.quality >= .55]
        if not pre or len(post)<2:
            return False,0.
        before = np.median([m.velocity for m in pre],axis=0)
        after = np.median([m.velocity for m in post],axis=0)
        delta = float(np.linalg.norm(after-before))
        rotation = abs(sum(m.rotation for m in post))
        return delta > .4 or rotation > 10.,delta

    def _reappeared_after_contact(self, contact, active, now, frame):
        """Look for one appearance-consistent car displaced along the crossing vehicle's path."""
        import cv2
        from src.track_identity import TrackIdentity

        car, carrier, before, across = contact["occlusion"]
        if car.track_id in active or frame is None:
            return None
        direction = across / max(np.linalg.norm(across), 1e-8)
        candidates = []
        for obj in active.values():
            if obj.cls != car.cls or obj.track_id in (car.track_id, carrier.track_id):
                continue
            if not .55 < obj.size / car.size < 2.0:
                continue
            displacement = np.subtract(obj.center, car.center) / car.size
            along = float(np.dot(displacement, direction))
            lateral = np.linalg.norm(displacement - along * direction)
            if not 1.0 < along < 5 or lateral > .85:
                continue
            history = self.history[obj.track_id]
            if any(contact["frame"] <= f < now - .55*self.fps for f, _ in history):
                continue
            appearance = TrackIdentity._appearance(frame, obj.bbox)
            if appearance is None or cv2.compareHist(contact["appearance"], appearance, cv2.HISTCMP_BHATTACHARYYA) > .48:
                continue
            candidates.append((obj.track_id, displacement))
        if len(candidates) != 1:
            contact.pop("reappeared", None)
            return None
        tid, displacement = candidates[0]
        previous, last, count = contact.get("reappeared", (None, None, 0))
        count = count + 1 if previous == tid and last == now-1 else 1
        contact["reappeared"] = tid, now, count
        if count >= max(3, round(.1*self.fps)):
            return self._changed(before, displacement / ((now-contact["frame"])/self.fps))
        return None

    def _merged_rear_contact(self, contact, active, now, visual):
        """Check a fast follower catching a slower vehicle that disappears at contact."""
        a, b = contact["a"], contact["b"]
        if a.cls not in (2, 5, 7) or b.cls not in (2, 5, 7):
            return None
        pairs = [(a, contact["va"], 0), (b, contact["vb"], 1)]
        (lead, slow, li), (rear, fast, ri) = sorted(pairs, key=lambda item: np.linalg.norm(item[1]))
        speed = np.linalg.norm(fast)
        lead_speed = np.linalg.norm(slow)
        if lead_speed < .3 or speed < 1.7*lead_speed or np.dot(fast, slow) < .75*speed*lead_speed:
            return None
        separation = np.subtract(lead.center, rear.center)
        if np.dot(separation, fast) < .82*np.linalg.norm(separation)*speed:
            return None
        if lead.track_id in active or rear.track_id not in active or not visual[ri][0] or visual[ri][1] < .6:
            return None
        last_frame, last_lead = self.history[lead.track_id][-1]
        if not .15*self.fps <= now-last_frame <= .65*self.fps:
            return None
        # The remaining box must cross the lost track's last observed footprint.
        trajectory = self._segment(rear.track_id, last_frame, now)
        if sum(self.compute_iou(last_lead.bbox, o.bbox) > .12 for o in trajectory) < 3:
            return None
        after = self._velocity(rear.track_id, last_frame+1, now)
        change = self._changed(fast, after)
        if after is not None and change[0] and np.linalg.norm(after) < .7*speed and change[2] > 15:
            return ri, change
        return None

    def detect_collisions(self, tracked_objects, frame_idx=0, frame=None):
        self.decisions.clear()
        now = frame_idx
        active = {o.track_id:o for o in tracked_objects}
        for tid,obj in active.items():
            h = self.history.setdefault(tid,deque())
            if h and (now-h[-1][0] > .6*self.fps or
                      self.compute_distance(obj.center,h[-1][1].center)/obj.size > max(.8,(now-h[-1][0])/self.fps*8)):
                h.clear()
                self.visual.pop(tid,None)
                self.rollovers.pop(tid,None)
            h.append((now,obj))
            while h and now-h[0][0] > 3*self.fps:
                h.popleft()
        for tid,obs in self.observations.items():
            h = self.visual.setdefault(tid,deque())
            h.append((now,obs))
            while h and now-h[0][0] > 3*self.fps:
                h.popleft()
        for tid in list(self.history):
            if now-self.history[tid][-1][0] > 3*self.fps:
                self.history.pop(tid,None)
                self.visual.pop(tid,None)
                self.rollovers.pop(tid,None)
        self.recent_alerts = {k:f for k,f in self.recent_alerts.items() if now-f < 5*self.fps}
        if self.camera_unstable:
            self.contacts.clear()
            self.rollovers.clear()
            return []
        objects = list(active.values())
        for i,a in enumerate(objects):
            for b in objects[i+1:]:
                ids = tuple(sorted((a.track_id,b.track_id)))
                if a.cls == b.cls == 0 or ids in self.contacts or ids in self.recent_alerts:
                    continue
                overlap = self.compute_iou(a.bbox,b.bbox)
                if not self.min_overlap <= overlap < .8:
                    continue
                pre_a = self._segment(a.track_id,now-self.pre_seconds*self.fps,now-.12*self.fps)
                pre_b = self._segment(b.track_id,now-self.pre_seconds*self.fps,now-.12*self.fps)
                if min(len(pre_a),len(pre_b))<3:
                    continue
                va = self._velocity(a.track_id,now-self.pre_seconds*self.fps,now-.12*self.fps)
                vb = self._velocity(b.track_id,now-self.pre_seconds*self.fps,now-.12*self.fps)
                if va is None or vb is None or max(np.linalg.norm(va),np.linalg.norm(vb)) < .4:
                    continue
                if a.cls == 0 or b.cls == 0:
                    vehicle_velocity = vb if a.cls == 0 else va
                    if np.linalg.norm(vehicle_velocity) < .75:
                        continue  # Walking up to a stopped car is not an impact.
                    person = a if a.cls == 0 else b
                    vehicle = b if a.cls == 0 else a
                    # Riders often have a separate, overlapping person box.
                    if vehicle.cls in {1,3} and abs(person.center[0]-vehicle.center[0]) < .35*vehicle.size:
                        continue
                size = (a.size+b.size)/2
                before = self.compute_distance(pre_a[0].center,pre_b[0].center)
                distance = self.compute_distance(a.center,b.center)
                if before-distance < .12*size:
                    continue
                # An established overlap is occlusion/perspective, not a new contact.
                if self.compute_iou(pre_a[0].bbox,pre_b[0].bbox) > .1:
                    continue
                self.contacts[ids] = dict(frame=now,a=a,b=b,va=va,vb=vb,iou=overlap,distance=distance)
                if frame is not None:
                    from src.track_identity import TrackIdentity
                    for car, carrier, before, across, prior in ((a,b,va,vb,pre_a),(b,a,vb,va,pre_b)):
                        # Partial overlap can change the reported class on the contact frame.
                        label, votes = Counter((obj.cls, obj.class_name) for obj in prior).most_common(1)[0]
                        if votes < len(prior)*.7:
                            continue
                        car = replace(car, cls=label[0], class_name=label[1])
                        if (car.cls != 2 or carrier.cls == 0 or carrier.size < 1.4*car.size
                                or min(np.linalg.norm(before), np.linalg.norm(across)) < .5
                                or abs(np.dot(before, across)) > .65*np.linalg.norm(before)*np.linalg.norm(across)):
                            continue
                        appearance = TrackIdentity._appearance(frame, car.bbox)
                        if appearance is not None:
                            self.contacts[ids].update(occlusion=(car,carrier,before,across), appearance=appearance)

        events=[]
        for ids,c in list(self.contacts.items()):
            age=(now-c['frame'])/self.fps
            if age < .2:
                self.record_decision("contact", "waiting_for_post_impact", tracks=ids, seconds=age)
                continue
            post = [self._velocity(o.track_id,c['frame']+.08*self.fps,now) for o in (c['a'],c['b'])]
            changes = [self._changed(v,p) for v,p in zip((c['va'],c['vb']),post)]
            visual = [self._visual_change(o.track_id,c['frame'],now) for o in (c['a'],c['b'])]
            changed=sum(v[0] for v in changes)
            # At least one actual pixel-motion response is required. A missing
            # track may be tolerated if the other has strong local impact evidence.
            missing=any(p is None for p in post)
            supported=(changed==2 and any(v[0] for v in visual)) or (
                changed>=1 and missing and any(v[1]>.9 for v in visual) and max(v[2] for v in changes)>40)
            # A vehicle can continue along its old heading after impact. A
            # large deflection of its partner plus pixel-motion responses on
            # BOTH participants is still evidence of physical interaction.
            supported |= (changed>=1 and all(v[0] for v in visual)
                          and max(v[2] for v in changes)>60 and max(v[1] for v in visual)>.9)
            if c['a'].cls == 0 or c['b'].cls == 0:
                person_index = 0 if c['a'].cls == 0 else 1
                pedestrian_response = changes[person_index]
                # An ordinary stop or slowdown while passing a vehicle can
                # change both tracked speed and optical flow. Require an
                # abrupt turn with meaningful displacement on the person.
                supported = (supported and changed == 2 and visual[person_index][1] > .8
                             and pedestrian_response[1] >= .75 and pedestrian_response[2] >= 35.)
            merged = None if supported else self._merged_rear_contact(c, active, now, visual)
            if merged:
                index, change = merged
                changes[index] = change
                changed = sum(v[0] for v in changes)
                supported = True
            if age >= self.post_seconds and "occlusion" in c and not supported:
                car, carrier, _, _ = c["occlusion"]
                carrier_index = int(carrier.track_id == c["b"].track_id)
                if (car.track_id not in active and changes[carrier_index][0]
                        and visual[carrier_index][1] > .9):
                    c["occlusion_supported"] = True
                if c.get("occlusion_supported"):
                    recovered = self._reappeared_after_contact(c, active, now, frame)
                    if recovered and recovered[0] and recovered[2] > 50:
                        changes[1-carrier_index] = recovered
                        changed = sum(v[0] for v in changes)
                        # Keep the contact-frame coordinates; resolve labels from the tracks.
                        carrier_labels = Counter((o.cls, o.class_name) for o in
                            self._segment(carrier.track_id, c["frame"], now))
                        label = carrier_labels.most_common(1)[0][0] if carrier_labels else (carrier.cls, carrier.class_name)
                        c[("a","b")[carrier_index]] = replace(carrier, cls=label[0], class_name=label[1])
                        c[("b","a")[carrier_index]] = car
                        supported = True
                    elif age < 2.8:
                        continue
            self.record_decision(
                "contact", "accepted" if supported else "expired" if age > self.post_seconds else "awaiting_support",
                tracks=ids, contact_frame=c["frame"], overlap=c["iou"], seconds=age,
                post_track_available=[p is not None for p in post], trajectory_changes=changes,
                optical_flow_changes=visual)
            if supported:
                a,b=c['a'],c['b']
                va,vb=c['va'],c['vb']
                typ='collision_unspecified'
                if a.cls==0 or b.cls==0:
                    typ='vehicle_pedestrian_collision'
                elif min(np.linalg.norm(va),np.linalg.norm(vb))>.35:
                    alignment=float(np.dot(va,vb)/(np.linalg.norm(va)*np.linalg.norm(vb)))
                    relative=np.subtract(b.center,a.center)
                    lateral=abs(va[0]*relative[1]-va[1]*relative[0])/max(1e-8,np.linalg.norm(va))
                    longitudinal_alignment=lateral < .3*((a.size+b.size)/2)
                    typ=('head_on_collision' if alignment<-.75 and longitudinal_alignment else
                         'rear_end_collision' if alignment>.85 and longitudinal_alignment else
                         'side_impact_collision' if abs(alignment)<.5 else typ)
                center=tuple((np.array(a.bbox[:2])+np.array(a.bbox[2:])+np.array(b.bbox[:2])+np.array(b.bbox[2:]))/4)
                events.append(CollisionEvent(a,b,c['iou'],c['distance'],max(0,a.deceleration,b.deceleration),
                    c['frame'],center,'rear_contact_with_track_loss' if merged else 'temporal_contact_and_visual_response',
                    'rear_end_collision' if merged else typ,
                    dict(approach=True,contact=True,post_motion_changes=changed,
                         local_visual_response=True,velocity_change=max(v[1] for v in changes),
                         rotation_after_contact=max(v[2] for v in changes),
                         motion_units='vehicle_diagonals_per_second',observation_seconds=age),
                    count_uncertain=missing,confirmed_frame=now))
                self.recent_alerts[ids]=now
                del self.contacts[ids]
            elif age>self.post_seconds:
                del self.contacts[ids]
        events.extend(self._rollover_events(active,now,frame))
        return events

    def _rollover_events(self, active, now, frame):
        events=[]
        for tid,obj in active.items():
            if obj.cls==0 or (tid,) in self.recent_alerts:
                continue
            obs=self.observations.get(tid)
            if obs is None or obs.points<8 or obs.quality<.65:
                if tid in self.rollovers:
                    self.record_decision("rollover_or_fall", "missing_reliable_local_flow", track=tid,
                                         points=obs.points if obs else 0, quality=obs.quality if obs else None)
                continue
            if frame is not None:
                height,width=frame.shape[:2]
                x1,y1,x2,y2=obj.bbox
                if min(x1,y1,width-x2,height-y2) < .02*min(width,height):
                    self.rollovers.pop(tid,None)
                    continue
            state=self.rollovers.get(tid)
            if state is None:
                history=self._segment(tid,now-.8*self.fps,now-.1*self.fps)
                if abs(obs.rotation)<4 or not history or max(o.speed for o in history)<.5:
                    continue
                self.rollovers[tid]=dict(start=now,initial=history[0],angle=obs.rotation,
                    absolute_angle=abs(obs.rotation),samples=1,stable=0.)
                continue
            if now-state['start']>2.5*self.fps:
                self.record_decision("rollover_or_fall", "expired", track=tid,
                                     rotation=state["angle"], stable_seconds=state["stable"])
                del self.rollovers[tid]
                continue
            state['angle']+=obs.rotation
            state['absolute_angle']+=abs(obs.rotation)
            state['samples']+=1
            state['stable']=state['stable']+obs.dt if abs(obs.rotation)<4 else 0.
            initial=state['initial']
            aspect=lambda o:(o.bbox[2]-o.bbox[0])/max(1.,o.bbox[3]-o.bbox[1])
            shape=abs(math.log(max(.01,aspect(obj)/aspect(initial))))
            # A rigid rotation alone could be a turn. Require persistent large
            # pose change, pre-motion and abnormal post-motion as well.
            stopped=obj.speed<max(.25,initial.speed*.5)
            coherent = abs(state['angle']) / max(1.,state['absolute_angle']) >= .7
            self.record_decision("rollover_or_fall", "pose_check", track=tid,
                                 rotation=state["angle"], coherent=coherent, shape_change=shape,
                                 stable_seconds=state["stable"], samples=state["samples"], stopped=stopped)
            if (abs(state['angle'])>=35 and coherent and shape>.45 and state['samples']>=4
                    and state['stable']>=.2 and stopped):
                obj=replace(obj,cls=initial.cls,class_name=initial.class_name)
                typ='motorcycle_fall' if obj.class_name in {'motorcycle','bicycle'} else 'rollover'
                events.append(CollisionEvent(obj,self._environment(),0,0,max(0,obj.deceleration),
                    now,tuple((np.array(obj.bbox[:2])+obj.bbox[2:])/2),
                    'visual_rotation_and_sustained_pose',typ,
                    dict(local_rotation_degrees=state['angle'],sustained_pose_seconds=state['stable'],
                         first_rotation_observed_sec=(state['start']-1)/self.fps,
                         pre_motion=True,shape_change=shape,post_motion_change=True,
                         velocity_change=abs(initial.speed-obj.speed),motion_units='vehicle_diagonals_per_second'),
                    confirmed_frame=now))
                self.recent_alerts[(tid,)]=now
                del self.rollovers[tid]
        return events
