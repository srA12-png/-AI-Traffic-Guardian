"""Temporal regression scenarios. Synthetic tests are not a real-video accuracy claim."""
import unittest
import numpy as np
from src.collision_detector import CollisionDetector, TrackedObject
from src.motion_evidence import LocalMotion


def car(tid,x,scale=1.,cls=2,name='car',y=200,width=80,height=40):
    return TrackedObject(tid,cls,name,[(x-width/2)*scale,(y-height/2)*scale,(x+width/2)*scale,(y+height/2)*scale],
                         (x*scale,y*scale),1.,0.,0.)


def sequence(fps=30,scale=1.,impact=True,occluded=False,camera=False):
    detector=CollisionDetector({},fps)
    events=[]
    for idx in range(1,round(2*fps)+1):
        t=(idx-1)/fps
        if impact and t>=1.:
            a,b=car(1,160-50*(t-1),scale),car(2,220+40*(t-1),scale)
            va,vb=(-.56,0),(.45,0)
        else:
            a,b=car(1,70+90*t,scale),car(2,310-90*t,scale)
            va,vb=(1.,0),(-1.,0)
        detector.observations={1:LocalMotion(va,quality=.95,points=20,dt=1/fps),2:LocalMotion(vb,quality=.95,points=20,dt=1/fps)}
        detector.camera_unstable=camera
        events.extend(detector.detect_collisions([a] if occluded and t>1. else [a,b],idx))
    return events


class CollisionMotionTests(unittest.TestCase):
    def test_head_on_response_is_resolution_and_fps_independent(self):
        for fps in (15,30,60):
            for scale in (.5,1.,2.):
                with self.subTest(fps=fps,scale=scale):
                    events=sequence(fps,scale)
                    self.assertEqual(len(events),1)
                    self.assertEqual(events[0].vehicle_count,2)
                    self.assertEqual({o.track_id for o in events[0].participants},{1,2})

    def test_close_passing_vehicles_do_not_collide(self):
        self.assertEqual(sequence(impact=False),[])

    def test_hit_and_run_is_not_rejected_for_continued_motion(self):
        self.assertEqual(len(sequence()),1)

    def test_missing_track_does_not_erase_strong_impact_evidence(self):
        events=sequence(occluded=True)
        self.assertEqual(len(events),1)
        self.assertTrue(events[0].count_uncertain)

    def test_camera_shake_cannot_supply_impact_evidence(self):
        self.assertEqual(sequence(camera=True),[])

    def test_parked_bikes_and_box_shape_jitter(self):
        d=CollisionDetector({})
        for i in range(90):
            a=car(1,160+i%2,name='motorcycle',cls=3,width=80+i%3*20)
            b=car(2,175-i%2,name='motorcycle',cls=3)
            a.aspect_ratio_change=1.2
            self.assertEqual(d.detect_collisions([a,b],i),[])

    def test_shape_change_and_stopping_without_visual_rotation_is_not_rollover(self):
        d=CollisionDetector({})
        for i in range(90):
            obj=car(1,100+min(i,30)*3,width=80 if i<30 else 30,height=40 if i<30 else 80)
            obj.speed=1. if i<30 else 0.
            obj.aspect_ratio_change=2.
            self.assertEqual(d.detect_collisions([obj],i),[])

    def test_normal_braking_without_visual_impact(self):
        d=CollisionDetector({})
        for i in range(90):
            t=i/30
            a=car(1,100+80*min(t,1))
            b=car(2,280)
            self.assertEqual(d.detect_collisions([a,b],i),[])

    def test_id_switch_does_not_create_collision(self):
        d=CollisionDetector({})
        for i in range(90):
            a=car(1 if i<30 else 100,100+i)
            b=car(2,150+i)
            self.assertEqual(d.detect_collisions([a,b],i),[])

    def test_rear_end_collision_is_not_discarded_for_same_direction_motion(self):
        d=CollisionDetector({})
        found=[]
        for i in range(90):
            t=i/30
            if t<1:
                a,b=car(1,100+150*t),car(2,300+20*t)
                va,vb=(1.68,0),(.22,0)
            else:
                a,b=car(1,250+35*(t-1)),car(2,320+100*(t-1))
                va,vb=(.39,0),(1.12,0)
            d.observations={1:LocalMotion(va,quality=1,points=20,dt=1/30),2:LocalMotion(vb,quality=1,points=20,dt=1/30)}
            found.extend(d.detect_collisions([a,b],i))
        self.assertEqual(len(found),1)

    def test_rollover_requires_local_rotation_and_persistent_pose(self):
        d=CollisionDetector({})
        found=[]
        for i in range(100):
            t=i/30
            obj=car(1,100+90*min(t,1),width=80 if t<1.4 else 35,height=40 if t<1.4 else 85)
            obj.speed=1. if t<1 else 0.
            rotation=5. if 1<=t<1.5 else 0.
            d.observations={1:LocalMotion((1,0) if t<1 else (0,0),rotation,.98,0,30,1/30)}
            found.extend(d.detect_collisions([obj],i))
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].accident_type,'rollover')
        self.assertEqual(found[0].vehicle_count,1)
