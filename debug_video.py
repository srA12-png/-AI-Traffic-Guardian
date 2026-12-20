"""
Diagnostic script to debug why accidents are not being detected.
Prints detailed frame-by-frame info about detections, tracking, and collision checks.
"""
import cv2
import numpy as np
import sys
sys.path.insert(0, '.')

from src.utils import load_config
from src.detector import ObjectDetector
from src.tracker import TrajectoryTracker
from src.collision_detector import CollisionDetector, TrackedObject
from src.pipeline import AccidentDetectionPipeline

VIDEO_PATH = r"C:\Users\SIVA REDDY\Downloads\Acccident Videos\video104.mp4"
CONFIG_PATH = "config/config.yaml"

def main():
    config = load_config(CONFIG_PATH)
    pipeline = AccidentDetectionPipeline(CONFIG_PATH)
    
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_idx = 0
    
    while cap.isOpened() and frame_idx < 300: # check first 300 frames
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        
        result = pipeline.detector.detect_and_track(frame)
        vehicles, persons = pipeline.detector.separate_vehicles_persons(result)
        
        tracked_objects = pipeline._build_tracked_objects(vehicles, frame_idx)
        
        # Print every frame's detections
        if len(tracked_objects) > 0:
            print(f"--- Frame {frame_idx} ---")
            
            for obj in tracked_objects:
                print(f"    [{obj.class_name} #{obj.track_id}] "
                      f"speed={obj.speed:.2f} (max={obj.max_speed_seen:.2f}) decel={obj.deceleration:.4f} "
                      f"dir_change={obj.direction_change:.1f}° "
                      f"center=({obj.center[0]},{obj.center[1]}) "
                      f"area_change={obj.bbox_area_change:.2f} ar_change={obj.aspect_ratio_change:.2f}")
            
            collisions = pipeline.collision_detector.detect_collisions(tracked_objects, frame_idx, frame)
            if collisions:
                for c in collisions:
                    print(f"  🚨 COLLISION DETECTED! Reason: {c.trigger_reason} (Max decel: {c.max_deceleration:.2f})")
    
    cap.release()
    print(f"\n=== Done. Processed {frame_idx} frames ===")

if __name__ == '__main__':
    main()
