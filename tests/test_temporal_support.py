import unittest
import numpy as np
import cv2
from src.motion_evidence import MotionEvidence
from src.collision_detector import TrackedObject,CollisionEvent
from src.crowd_analyzer import CrowdAnalyzer,CrowdResult
from src.severity_classifier import SeverityClassifier
from src.incident_registry import IncidentRegistry
from src.tracker import TrajectoryTracker


def event(frame,ids,center=100):
    objects=[TrackedObject(i,2,'car',[center-20,50,center+20,90],(center,70),0,0,0) for i in ids]
    a=objects[0];b=objects[1] if len(objects)>1 else TrackedObject(-1,-1,'environment',[],(0,0),0,0,0)
    return CollisionEvent(a,b,0,0,0,frame,(center,70),extra_objects=objects[2:],confirmed_frame=frame)


class TemporalSupportTests(unittest.TestCase):
    def test_secondary_rollover_promotes_merged_collision_without_extra_report(self):
        registry=IncidentRegistry(30)
        first=event(30,[1,2]);registry.add(first)
        rollover=event(50,[1]);rollover.accident_type='rollover'
        self.assertFalse(registry.add(rollover))
        self.assertEqual(len(registry.events),1)
        self.assertEqual(first.vehicle_count,2)
        self.assertEqual(SeverityClassifier({}).classify(first).severity,'SERIOUS')

    def test_crowd_alone_never_promotes_severity(self):
        c=SeverityClassifier({})
        e=event(1,[1,2])
        self.assertEqual(c.classify(e,CrowdResult(0,0,'LOW',0)),c.classify(e,CrowdResult(80,80,'HIGH',80)))
        self.assertNotIn('fire',c.weights)
        self.assertNotIn('crowd',c.weights)

    def test_severe_rollover_has_no_fabricated_deceleration_or_confidence(self):
        e=event(1,[1]);e.accident_type='rollover'
        result=SeverityClassifier({}).classify(e)
        self.assertEqual(result.severity,'SERIOUS')
        self.assertEqual(result.breakdown['motion'],0.)
        self.assertLess(result.score,.5)

    def test_multi_vehicle_merges_only_contact_participants(self):
        registry=IncidentRegistry(30)
        first=event(30,[1,2]);self.assertTrue(registry.add(first))
        self.assertFalse(registry.add(event(36,[2,3])))
        self.assertFalse(registry.add(event(39,[1,2])))
        self.assertEqual(first.vehicle_count,3)
        self.assertEqual(first.accident_type,'multi_vehicle_collision')
        self.assertTrue(registry.add(event(60,[9,10],center=700)))
        self.assertEqual(len(registry.events),2)

    def test_video_time_and_incident_location_drive_crowd_context(self):
        c=CrowdAnalyzer({})
        c.observe(1.,[[10,10,20,20]],[1])
        boxes=[[10,10,20,20]]*4+[[800,800,850,850]]
        c.observe(4.,boxes,[1,2,3,4,5])
        near=c.analyze([], (15,15),timestamp=2.,radius=80)
        far=c.analyze([], (850,850),timestamp=2.,radius=80)
        self.assertEqual(near.persons_in_zone,4)
        self.assertEqual(near.accumulation_rate,1.)
        self.assertTrue(near.gathering)
        self.assertFalse(far.gathering)

    def test_normalized_trajectory_matches_across_fps_and_resolutions(self):
        speeds=[]
        for fps,scale in [(15,1),(30,2),(60,.5)]:
            tracker=TrajectoryTracker({},fps)
            for i in range(fps):
                x=80*i/fps
                tracker.update(1,[x*scale,0,(x+80)*scale,40*scale],i)
            speeds.append(tracker.get_track_info(1).speed)
        np.testing.assert_allclose(speeds,speeds[0],rtol=.01)

    def test_static_and_brightness_changes_are_not_vehicle_rotation(self):
        rng=np.random.default_rng(4)
        frame=rng.integers(20,200,(240,320,3),dtype=np.uint8)
        obj=TrackedObject(1,2,'car',[80,60,180,130],(130,95),0,0,0)
        motion=MotionEvidence(30)
        motion.update(frame,[obj],1)
        observations=motion.update(np.minimum(frame.astype(int)+15,255).astype(np.uint8),[obj],4)
        if 1 in observations:
            self.assertLess(abs(observations[1].rotation),1.)
            self.assertLess(np.linalg.norm(observations[1].velocity),.1)

    def test_camera_translation_is_removed_from_object_flow(self):
        rng=np.random.default_rng(5)
        frame=rng.integers(0,255,(240,320,3),dtype=np.uint8)
        a=TrackedObject(1,2,'car',[90,60,180,130],(135,95),0,0,0)
        b=TrackedObject(1,2,'car',[93,62,183,132],(138,97),0,0,0)
        motion=MotionEvidence(30);motion.update(frame,[a],1)
        translated=cv2.warpAffine(frame,np.array([[1,0,3],[0,1,2]],dtype=float),(320,240))
        observations=motion.update(translated,[b],4)
        self.assertIn(1,observations)
        self.assertLess(np.linalg.norm(observations[1].velocity),.1)
