"""Video analysis, evidence persistence, incident reporting and demo notification."""
import json
import math
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

# Keep fatal decoder errors visible while avoiding repeated recoverable FFmpeg messages.
# Override OPENCV_FFMPEG_LOGLEVEL=16 when diagnosing a damaged video.
import os
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")

import cv2
import numpy as np

from src import video_overlay
from src.utils import VideoWriter, save_alerts, setup_logger, create_alert_json
from src.detector import DetectionResult, ObjectDetector
from src.tracker import TrajectoryTracker
from src.collision_detector import CollisionDetector, TrackedObject
from src.motion_evidence import MotionEvidence
from src.incident_registry import IncidentRegistry
from src.track_identity import TrackIdentity
from src.severity_classifier import SeverityClassifier
from src.crowd_analyzer import CrowdAnalyzer
from src.occluded_motorcycle import OccludedMotorcycle


class AccidentDetectionPipeline:
    def __init__(self, config=None):
        if isinstance(config, str):
            from src.utils import load_config
            config = load_config(config)
        self.config = config or {}
        self.logger = setup_logger('AccidentPipeline')
        self.detector = None
        self.region_model = None
        self.last_output = None

    def _reset_analysis(self, fps):
        self.tracker = TrajectoryTracker(self.config.get('tracking', {}), fps)
        self.rollover_recovery = None
        self.motorcycle_recovery = None
        self.rollover_pose = None
        checkpoint = self.config.get("collision", {}).get("rollover_checkpoint")
        if checkpoint:
            from ultralytics import YOLO
            from src.lost_vehicle_rollover import LostVehicleRollover
            if not Path(checkpoint).is_file():
                raise ValueError(f"Rollover checkpoint is missing: {checkpoint}")
            if self.region_model is None:
                self.region_model = YOLO(checkpoint)
            self.rollover_recovery = LostVehicleRollover(fps)
            if self.config["collision"].get("rollover_pose_recovery"):
                from src.rollover_pose_trial import RolloverPoseTrial
                self.rollover_pose = RolloverPoseTrial(fps)
            if self.config["collision"].get("motorcycle_occlusion_recovery"):
                self.motorcycle_recovery = OccludedMotorcycle(fps)
        from src.region_candidates import RegionCandidates
        self.region_candidates = RegionCandidates(fps)
        self.collision_detector = CollisionDetector(self.config.get('collision', {}), fps)
        self.motion = MotionEvidence(fps)
        self.identities = TrackIdentity(fps)
        self.incidents = IncidentRegistry(fps)
        self.severity_classifier = SeverityClassifier(self.config.get('severity', {}))
        self.crowd_analyzer = CrowdAnalyzer(self.config.get('crowd_analysis', {}))
        if self.detector is not None:
            self.detector.reset_tracking()

    def _build_tracked_objects(self, detections, frame_idx):
        objects=[]
        for tid, box, cls, name in zip(detections.track_ids,detections.boxes,detections.classes,detections.class_names):
            self.tracker.update(tid,box,frame_idx,self.motion.camera_shift)
            info=self.tracker.get_track_info(tid)
            objects.append(TrackedObject(tid,cls,name,box,info.center,info.speed,info.deceleration,
                info.direction_change,info.bbox_area_change,info.aspect_ratio_change,info.max_speed_seen,
                info.speed_ratio,info.velocity,info.age_sec))
        self.tracker.cleanup_stale_tracks(frame_idx)
        return objects

    def process_video(self, video_path, output_path=None, *, on_alert=None, on_evidence=None, on_progress=None):
        from src.ambulance_caller import resolve_location
        settings=self.config.get('emergency',{})
        location=resolve_location(settings.get('location'))
        run_id=uuid4().hex
        root=Path(output_path or self.config.get('video',{}).get('output_dir','output'))
        # Explicit output directories are owned by the caller (dashboard uses a
        # UUID already). The CLI supplies its own unique run directory too.
        output=root
        self.last_output=str(output)
        evidence=output/'evidence'
        archive=Path(self.config.get('video',{}).get('archive_dir','output/all_evidence'))
        source=Path(video_path)
        cap=cv2.VideoCapture(str(source))
        playback=None
        writer=None
        diagnostics=None
        alerts=[]
        started=time.perf_counter()
        try:
            if not cap.isOpened():
                raise ValueError(f'Cannot read video {source.name}')
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps<=0:
                raise ValueError('Video has no valid frame rate; re-export it with a fixed frame rate.')
            total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            width,height=int(cap.get(3)),int(cap.get(4))
            delay=max(1,round(3*fps))
            # Retain exact source pixels when the temporal buffer fits 128 MiB.
            # Large recordings fall back to rereading rather than exhausting RAM.
            cache_frames = (delay + 1) * width * height * 3 <= 128 * 1024 * 1024
            self._reset_analysis(fps)
            evidence.mkdir(parents=True,exist_ok=True)
            archive.mkdir(parents=True,exist_ok=True)
            save_alerts([],str(output/'alerts.json'))
            if self.config.get('video',{}).get('save_annotated',True):
                writer=VideoWriter(str(output/f'{source.stem}_annotated.mp4'),fps,(width,height))
                if not cache_frames:
                    playback=cv2.VideoCapture(str(source))
            if self.config.get('video',{}).get('diagnostics',False):
                diagnostics=(output/'motion_diagnostics.jsonl').open('w',encoding='utf-8')
            pending=deque()
            frames=0
            epoch=0
            if self.detector is None:
                self.detector=ObjectDetector(self.config.get('detection',{}))
            notified=0

            caption_until = 0
            caption = []

            def finish_frame():
                nonlocal playback,notified,caption_until,caption
                idx,people,events,tracks,original=pending.popleft()
                if not events and writer is None:
                    return
                if original is None:
                    if playback is None:
                        playback=cv2.VideoCapture(str(source))
                    if writer is None:
                        playback.set(cv2.CAP_PROP_POS_FRAMES,idx-1)
                    ok,original=playback.read()
                    if not ok:
                        raise ValueError(f'Cannot read evidence frame {idx}')
                video_frame=original.copy()
                for tid, name, bounds in tracks:
                    video_overlay.box(video_frame, bounds, f"{name} #{tid}",
                                      video_overlay.CYAN if name == "person" else video_overlay.GREEN)
                for event in events:
                    timestamp=(event.frame_idx-1)/fps
                    crowd=self.crowd_analyzer.analyze(people.boxes,event.collision_center,(height,width),
                        timestamp=timestamp,radius=max(o.size for o in event.participants)*2)
                    severity=self.severity_classifier.classify(event,crowd,event.vehicle_count,idx)
                    details=dict(description=severity.description,location=location,trigger=event.trigger_reason,
                        accident_type=event.accident_type,vehicles_involved=event.vehicle_count,
                        vehicle_count_status='minimum_observed' if event.count_uncertain else 'observed_participants',
                        vehicle_count_limitation='Occlusion or missing track: additional participants cannot be ruled out.' if event.count_uncertain else None,
                        participants=[dict(track_id=o.track_id,class_name=o.class_name,bbox=o.bbox) for o in event.participants],
                        incident_region=event.region,visual_evidence=event.evidence,crowd=asdict(crowd),
                        severity_breakdown=severity.breakdown,severity_interpretation='Estimated visual severity; medical injuries are unknown.',
                        timestamp_kind='visual_confirmation' if event.accident_type in {'rollover','motorcycle_fall'} else 'observed_contact',
                        impact_timestamp_sec=None if event.accident_type in {'rollover','motorcycle_fall'} else timestamp,
                        confirmed_at_sec=(event.confirmed_frame-1)/fps)
                    alert=create_alert_json(event.frame_idx,fps,severity.severity,severity.score,details)
                    alert['incident_id']=f'{run_id}-{len(alerts)+1}'
                    alert['analysis_id']=run_id
                    annotated=original.copy()
                    color={'SERIOUS':(0,0,255),'MODERATE':(0,170,255)}.get(severity.severity,(0,180,100))
                    # Only supported participants are highlighted. Passing and
                    # parked vehicles receive no accident labels.
                    for obj in event.participants:
                        x1,y1,x2,y2=map(int,obj.bbox)
                        cv2.rectangle(annotated,(x1,y1),(x2,y2),color,3)
                        cv2.putText(annotated,f'{severity.severity}: {obj.class_name}',(max(0,x1),max(20,y1-7)),0,.6,color,2)
                    if writer:
                        video_overlay.draw_incident(video_frame, event, severity.severity)
                        count = f"{event.vehicle_count}+" if event.count_uncertain else str(event.vehicle_count)
                        caption = [f"{timestamp:.2f}s | {event.accident_type.replace('_', ' ')} | Estimated {severity.severity}",
                                   f"Involved vehicles: {count}   People near incident at event: {crowd.persons_in_zone}"]
                        caption_until = idx + round(fps)
                    name=f'{source.stem}_{alert["incident_id"]}_{severity.severity}.jpg'
                    for folder in dict.fromkeys((evidence,archive)):
                        if not cv2.imwrite(str(folder/name),annotated):
                            raise OSError('Could not save incident evidence')
                    alert['evidence']=str(evidence/name)
                    alerts.append(alert)
                    save_alerts(alerts,str(output/'alerts.json'))
                    if on_evidence:
                        on_evidence(alert)
                    if severity.severity=='SERIOUS':
                        # Each distinct supported incident may call once. A new
                        # analysis deliberately gets new IDs and can call again.
                        limit=settings.get('max_demo_calls_per_analysis')
                        self._notify(alert,location,settings,event.vehicle_count,source,
                                     skip_call=limit is not None and notified>=limit)
                        notified+=1
                        save_alerts(alerts,str(output/'alerts.json'))
                    if on_alert:
                        on_alert(alert)
                if writer:
                    if idx <= caption_until:
                        video_overlay.event_caption(video_frame, caption)
                    writer.write(video_frame)

            while True:
                ok,frame=cap.read()
                if not ok:
                    break
                frames+=1
                if on_progress and (frames == 1 or frames % max(1, round(fps)) == 0):
                    on_progress(frames, total_frames)
                detections=self.detector.detect_and_track(frame)
                detections.track_ids=[tid+epoch for tid in detections.track_ids]
                detections=self.identities.update(detections,frame,frames)
                raw=[TrackedObject(tid,cls,name,box,((box[0]+box[2])/2,(box[1]+box[3])/2),0,0,0)
                     for tid,cls,name,box in zip(detections.track_ids,detections.classes,detections.class_names,detections.boxes)]
                observations=self.motion.update(frame,raw,frames)
                for tid, ghost in self.motion.propagated.items():
                    if tid not in detections.track_ids and not any(
                        CollisionDetector.compute_iou(ghost.bbox,box)>.5 for box in detections.boxes
                    ):
                        detections.track_ids.append(tid)
                        detections.boxes.append(ghost.bbox)
                        detections.classes.append(ghost.cls)
                        detections.class_names.append(ghost.class_name)
                        detections.confidences.append(0.)
                if self.motion.scene_cut:
                    self.tracker=TrajectoryTracker(self.config.get('tracking',{}),fps)
                    self.collision_detector=CollisionDetector(self.config.get('collision',{}),fps)
                    self.detector.reset_tracking()
                    self.identities=TrackIdentity(fps)
                    if self.motorcycle_recovery is not None:
                        self.motorcycle_recovery = OccludedMotorcycle(fps)
                    epoch+=1000000
                    detections=DetectionResult([],[],[],[],[])
                objects=self._build_tracked_objects(detections,frames)
                _,people=self.detector.separate_vehicles_persons(detections)
                self.crowd_analyzer.observe((frames-1)/fps,people.boxes,people.track_ids)
                self.collision_detector.observations=observations
                self.collision_detector.camera_unstable=self.motion.camera_unstable
                self.collision_detector.diagnostics_enabled = diagnostics is not None
                events=self.collision_detector.detect_collisions(objects,frames,frame)
                if self.motorcycle_recovery is not None:
                    recovery = self.motorcycle_recovery
                    regions = []
                    if (recovery.pending and not recovery.reported
                            and (frames-1) % max(1, round(fps/12)) == 0):
                        result = self.region_model.predict(frame, classes=[0], conf=.45,
                                                          device=self.detector.device, verbose=False)[0]
                        regions = [dict(bbox=b[:4], confidence=b[4], class_id=int(b[5]))
                                   for b in result.boxes.data.cpu().tolist()]
                    recovered = recovery.update(frames, objects, regions, self.motion.camera_unstable)
                    if recovered and not events:
                        events.append(recovered)
                if self.rollover_recovery is not None:
                    boxes = []
                    unstable = self.motion.camera_unstable or self.motion.scene_cut
                    if not unstable and (frames-1) % max(1, round(fps/10)) == 0:
                        result = self.region_model.predict(frame, classes=[0], conf=.30,
                                                          device=self.detector.device, verbose=False)[0]
                        boxes = [dict(bbox=b[:4], confidence=b[4], class_id=int(b[5]))
                                 for b in result.boxes.data.cpu().tolist()]
                    rollover = self.rollover_recovery.update(frame, frames, objects, boxes, unstable)
                    if rollover and not any(event.accident_type == "rollover" for event in events):
                        events.append(rollover)
                if self.rollover_pose is not None:
                    from src.collision_detector import CollisionEvent
                    regions = []
                    if not self.motion.camera_unstable and not self.motion.scene_cut and (
                            self.rollover_pose.pending or any(o.aspect_ratio_change >= .45 and o.speed >= 1.
                                                             and o.cls in (2, 5, 7) for o in objects)):
                        if (frames-1) % max(1, round(fps/12)) == 0:
                            result = self.region_model.predict(frame, classes=[0], conf=.23,
                                                              device=self.detector.device, verbose=False)[0]
                            regions = [dict(bbox=b[:4], confidence=b[4], class_id=int(b[5]))
                                       for b in result.boxes.data.cpu().tolist()]
                    for pose in self.rollover_pose.update(frames, objects, regions,
                            cut=self.motion.scene_cut, unstable=self.motion.camera_unstable):
                        if not any(event.accident_type == "rollover" for event in events):
                            events.append(CollisionEvent(pose.vehicle, CollisionDetector._environment(),
                                0., 0., 0., pose.frame, pose.vehicle.center,
                                "abrupt_vehicle_pose_after_contact", "rollover",
                                dict(local_visual_response=True), count_uncertain=True,
                                confirmed_frame=pose.confirmation_frame))
                if self.config.get("collision", {}).get("independent_regions", False) and self.region_model is not None:
                    if self.motion.sampled:
                        prediction = self.region_model.predict(frame, classes=[0], conf=.45,
                            device=self.detector.device, verbose=False)[0]
                        regions = [dict(bbox=b[:4], confidence=b[4]) for b in prediction.boxes.data.cpu().tolist()]
                        events.extend(self.region_candidates.update(frames, objects, regions,
                            observations, self.motion.camera_unstable or self.motion.scene_cut))
                if diagnostics:
                    diagnostics.write(json.dumps(dict(frame=frames,objects=[asdict(o) for o in objects],
                        motion={tid:asdict(m) for tid,m in observations.items()},cut=self.motion.scene_cut,
                        unstable=self.motion.camera_unstable,events=[e.accident_type for e in events],
                        region_decisions=self.region_candidates.decisions,
                        decisions=getattr(self.collision_detector, "decisions", [])))+'\n')
                tracks = [(tid, name, tuple(bounds)) for tid, name, bounds, confidence in zip(
                    detections.track_ids, detections.class_names, detections.boxes, detections.confidences
                ) if confidence > 0] if writer else []
                pending.append((frames,people,[],tracks,frame.copy() if cache_frames else None))
                for event in events:
                    if self.incidents.add(event):
                        offset=frames-event.frame_idx
                        if 0<=offset<len(pending):
                            pending[-1-offset][2].append(event)
                if len(pending)>delay:
                    finish_frame()
            if not frames:
                raise ValueError('Video contains no decodable frames')
            if total_frames and frames < total_frames:
                for alert in alerts:
                    alert['analysis_status'] = 'incomplete'
                save_alerts(alerts,str(output/'alerts.json'))
                (output/'analysis.json').write_text(json.dumps(dict(
                    analysis_id=run_id, source_name=source.name, frames=frames,
                    expected_frames=total_frames, status='incomplete',
                    error='Video decoding stopped before the reported end. Re-export the source video.'
                ), indent=2), encoding='utf-8')
                raise ValueError(f'Incomplete video analysis: decoded {frames} of {total_frames} reported frames. '
                                 'Saved incidents remain available; re-export the video before retrying.')
            while pending:
                finish_frame()
            if on_progress:
                on_progress(frames, frames)
            for alert in alerts:
                alert['analysis_status'] = 'complete'
            save_alerts(alerts,str(output/'alerts.json'))
            elapsed=time.perf_counter()-started
            summary=dict(analysis_id=run_id,source_name=source.name,frames=frames,video_fps=fps,
                processing_seconds=elapsed,processing_fps=frames/elapsed,
                device=str(getattr(self.detector,'device','unknown')),incidents=len(alerts),
                vehicle_checkpoint=self.config.get('detection', {}).get('model_path', 'yolo11s.pt'),
                event_detector=type(self.collision_detector).__name__,
                limitations=['General COCO object detection plus uncalibrated temporal heuristics; not a validated accident classifier.',
                             'Already overturned scenes without a visible transition cannot be reliably recognized.',
                             'Severe occlusion, small objects, cuts and out-of-plane rotation can hide collisions.',
                             'Obstacle identity and medical injuries cannot be inferred by this model.'])
            (output/'analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            return alerts
        finally:
            cap.release()
            if playback:
                playback.release()
            if writer:
                writer.release()
            if diagnostics:
                diagnostics.close()

    @staticmethod
    def _notify(alert,location,settings,vehicle_count,video_path=None,skip_call=False):
        from src.ambulance_caller import dispatch_ambulance_async,trigger_bolna_demo_call
        incident={k:alert[k] for k in ('incident_id','severity','score','timestamp_sec','frame_idx')}
        incident.update(description=alert['details']['description'],vehicles_involved=vehicle_count)
        response,worker=dispatch_ambulance_async(incident,location,settings.get('webhook_url'))
        if worker:
            worker.join()
        alert['emergency_response']=response
        if skip_call:
            alert['bolna_demo_call']={'status':'demo_call_limit'}
        else:
            # Durable per-incident reservation also protects process restarts.
            requested_at = datetime.now(timezone.utc).isoformat()
            call = trigger_bolna_demo_call(incident,location,
                settings=settings.get('bolna'),fingerprint=alert['incident_id'])
            call['requested_at'] = requested_at
            if call['status'] == 'initiated':
                call['accepted_at'] = datetime.now(timezone.utc).isoformat()
            alert['bolna_demo_call'] = call

    def process_webcam(self,camera_id=0):
        raise ValueError('Select a recorded camera clip using --video for this demo.')
