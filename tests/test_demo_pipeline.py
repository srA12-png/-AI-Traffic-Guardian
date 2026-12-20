"""Evidence-before-call, incident deduplication, annotated export and upload reset."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import cv2
import numpy as np
from src.pipeline import AccidentDetectionPipeline
from src.collision_detector import CollisionEvent,TrackedObject
from src.detector import DetectionResult
from src.demo_receiver import demo_receiver


def event(frame,tid,x):
    car=TrackedObject(tid,2,'car',[x,30,x+35,90],(x+17.5,60),0,0,0)
    env=TrackedObject(-1,-1,'environment',[],(0,0),0,0,0)
    return CollisionEvent(car,env,0,0,0,frame,car.center,'visual_rotation_and_sustained_pose','rollover',
                          {'local_rotation_degrees':80,'velocity_change':1.},confirmed_frame=frame)


class DemoPipelineTests(unittest.TestCase):
    def test_evidence_precedes_one_notification_per_incident_and_next_analysis_can_call_again(self):
        with tempfile.TemporaryDirectory() as temp,demo_receiver() as (endpoint,receipts):
            root=Path(temp); clip=root/'traffic.avi'
            writer=cv2.VideoWriter(str(clip),cv2.VideoWriter_fourcc(*'MJPG'),10,(256,128))
            for _ in range(50):writer.write(np.zeros((128,256,3),np.uint8))
            writer.release()
            config={'video':{'save_annotated':True,'archive_dir':str(root/'archive')},'emergency':{
                'location':{'latitude':17.6,'longitude':83.2},'webhook_url':endpoint,
                'bolna':{'BOLNA_SIMULATION_MODE':'true'}}}
            pipeline=AccidentDetectionPipeline(config)
            detector=Mock()
            detector.device='cpu'
            detector.detect_and_track.side_effect=lambda frame:DetectionResult([],[],[],[],[])
            detector.separate_vehicles_persons.side_effect=lambda det:(det,det)
            pipeline.detector=detector
            steps=[]
            out=root/'first'
            def show_evidence(alert):
                saved=json.loads((out/'alerts.json').read_text())
                self.assertEqual(saved[-1]['incident_id'],alert['incident_id'])
                self.assertTrue(Path(alert['evidence']).is_file())
                steps.append('evidence')
            from src.ambulance_caller import trigger_bolna_demo_call
            def call(*args,**kwargs):
                self.assertEqual(steps[-1],'evidence');steps.append('call')
                return trigger_bolna_demo_call(*args,**kwargs)
            def collision_detector(*args,**kwargs):
                d=Mock()
                d.detect_collisions.side_effect=lambda objects,index,frame: (
                    [event(index,1,15)] if index in (7,8) else [event(index,2,190)] if index==25 else [])
                return d
            with patch('src.pipeline.CollisionDetector',side_effect=collision_detector),patch(
                'src.ambulance_caller.trigger_bolna_demo_call',side_effect=call):
                first=pipeline.process_video(str(clip),str(out),on_evidence=show_evidence)
                out=root/'second'
                second=pipeline.process_video(str(clip),str(out),on_evidence=show_evidence)
            self.assertEqual([len(first),len(second),len(receipts)],[2,2,4])
            self.assertEqual(steps,['evidence','call']*4)
            self.assertTrue(set(a['incident_id'] for a in first).isdisjoint(a['incident_id'] for a in second))
            self.assertEqual(first[0]['details']['vehicles_involved'],1)
            self.assertEqual(detector.reset_tracking.call_count,2)
            cap=cv2.VideoCapture(str(out/'traffic_annotated.mp4'))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),50);cap.release()
