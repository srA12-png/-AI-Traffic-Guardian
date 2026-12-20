"""Offline A/B experiment. This module is never loaded by the application."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path("D:/CCAI_Training")
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.environ.update(BOLNA_SIMULATION_MODE="true", YOLO_CONFIG_DIR=str(ROOT / "yolo_config"))
os.environ.pop("EMERGENCY_WEBHOOK_URL", None)

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from src.collision_detector import CollisionDetector
from src.pipeline import AccidentDetectionPipeline
from tools.evaluate_accidents import CASES, metrics

HIGHWAY_ONLY = "--highway-only" in sys.argv
FUSION = "--cnn-fusion" in sys.argv
UNLABELED = "--unlabeled-111" in sys.argv
OUT = ROOT / ("runs/cnn_motion_fusion_video111" if UNLABELED else
              "runs/cnn_motion_fusion" if FUSION else
              "runs/video_validation_highway" if HIGHWAY_ONLY else "runs/video_validation")
OUT.mkdir(parents=True, exist_ok=True)

def choose_threshold(model):
    scores = {t: np.zeros(3, dtype=int) for t in (.25, .4, .55, .7)}
    data = ROOT / "training/cctv_research_v1"
    for result in model.predict(str(data / "images/val"), stream=True, classes=[0],
                                conf=.25, device=0, verbose=False):
        labels = (data / "labels/val" / (Path(result.path).stem + ".txt")).read_text().splitlines()
        h, w = result.orig_shape
        truth = []
        for line in labels:
            cls, x, y, width, height = map(float, line.split())
            if cls == 0:
                truth.append([(x-width/2)*w, (y-height/2)*h, (x+width/2)*w, (y+height/2)*h])
        boxes = result.boxes.xyxy.cpu().tolist()
        confidence = result.boxes.conf.cpu().tolist()
        for threshold, tally in scores.items():
            remaining = list(truth)
            hits = false = 0
            for box, score in sorted(zip(boxes, confidence), key=lambda pair: -pair[1]):
                if score < threshold:
                    continue
                overlap = [CollisionDetector.compute_iou(box, gt) for gt in remaining]
                if overlap and max(overlap) >= .5:
                    remaining.pop(int(np.argmax(overlap)))
                    hits += 1
                else:
                    false += 1
            tally += [hits, false, len(remaining)]
    stats = {}
    for threshold, (tp, fp, fn) in scores.items():
        stats[threshold] = dict(tp=int(tp), fp=int(fp), fn=int(fn), recall=float(tp/max(1,tp+fn)),
                                precision=float(tp/max(1,tp+fp)), f1=float(2*tp/max(1,2*tp+fp+fn)))
    floor = stats[.25]["recall"] - .05
    best = max((t for t in scores if stats[t]["recall"] >= floor), key=lambda t: stats[t]["f1"])
    (OUT / "thresholds.json").write_text(json.dumps(dict(chosen=best, validation=stats), indent=2))
    return best

def experiment():
    if FUSION:
        import torch
        cv2.setNumThreads(2)
        torch.set_num_threads(2)
    model = YOLO(str(ROOT / "runs/cctv_research_batch4/weights/best.pt"))
    threshold = (json.loads((ROOT / "runs/video_validation/thresholds.json").read_text())["chosen"]
                 if HIGHWAY_ONLY or FUSION else choose_threshold(model))
    print("Selected confidence", threshold, flush=True)
    cnn_checkpoint = ROOT / "runs/scene_resnet18_highway_v1/best.pt"
    if FUSION:
        from src.scene_cnn import SceneCNN
        cnn_threshold = json.loads(cnn_checkpoint.with_name("metrics.json").read_text())["validation"]["threshold"]
        cnn = SceneCNN(cnn_checkpoint, cnn_threshold)

    class CorroboratedCollisionDetector(CollisionDetector):
        def __init__(self, config, fps):
            super().__init__(config, fps)
            self.regions = []
            if FUSION:
                cnn.reset()

        def detect_collisions(self, objects, frame_idx=0, frame=None):
            self.regions = [(i,r) for i,r in self.regions if frame_idx-i <= self.fps]
            if FUSION and self.camera_unstable:
                self.regions.clear()
                cnn.reset()
            if not self.camera_unstable and frame is not None and frame_idx % max(1, round(self.fps/10)) == 0:
                if not FUSION or cnn.predict(frame, frame_idx/self.fps)["sustained_scene_candidate"]:
                    result = model.predict(frame, classes=[0], conf=threshold, device=0, verbose=False)[0]
                    self.regions.append((frame_idx, result.boxes.xyxy.cpu().tolist()))
            return super().detect_collisions(objects, frame_idx, frame)

        def _visual_change(self, tid, contact, now):
            supported, delta = super()._visual_change(tid, contact, now)
            if supported or delta < .25:
                return supported, delta
            history = self._segment(tid, contact, contact)
            if not history:
                return supported, delta
            # Repeated localization corroborates weak optical-flow change.
            # The base detector still requires track approach, contact and a trajectory response.
            box = history[0].bbox
            votes = [i for i, regions in self.regions if contact <= i <= now and
                     any(self.compute_iou(box, region) >= .2 for region in regions)]
            return len(votes) >= 3 and votes[-1]-votes[0] >= .15*self.fps, delta

    root = Path.home() / "Desktop/CCAI Videos"
    clips = [(root/name, intervals, count, kind) for name, intervals, count, kind in CASES]
    clips += [(p, [], 0, "negative") for p in [
        PROJECT/"data/demo/parked-bikes.mp4",
        PROJECT/"output/upgrade_validation/controls/normal-traffic.mp4",
        PROJECT/"output/upgrade_validation/controls/crowd-and-passing.mp4"]]
    if HIGHWAY_ONLY:
        highway = ROOT / "prepared/highway/video"
        clips = [(highway / f"cctv052x{suffix}.avi", [], 0, "sample_reviewed_normal")
                 for suffix in ("2004080516x01648", "2004080607x01840",
                                "2004080612x00006", "2004080617x00071")]
    if FUSION:
        clips += [(ROOT / "prepared/highway/video" / f"cctv052x{suffix}.avi", [], 0, "sample_reviewed_normal")
                  for suffix in ("2004080607x01840", "2004080612x00006", "2004080617x00071")]
    if UNLABELED:
        clips = [(root / "video111.mp4", [], None, "unverified_impact_time")]
    results = {"baseline": [], "candidate": []}
    comparison = OUT / "comparison.json"
    if FUSION and comparison.exists():
        results = {key: value["cases"] for key, value in json.loads(comparison.read_text()).items()}
    for clip, intervals, count, kind in clips:
        if not clip.is_file():
            print("Missing", clip, flush=True)
            continue
        for arm, detector in [("baseline", CollisionDetector), ("candidate", CorroboratedCollisionDetector)]:
            if any(case["video"] == clip.name for case in results[arm]):
                continue
            cfg = yaml.safe_load((PROJECT/"config/config.yaml").read_text())
            out = OUT / arm / clip.stem
            cfg["detection"]["device"] = 0
            if FUSION:
                cfg["collision"]["rollover_checkpoint"] = str(ROOT / "runs/cctv_research_batch4/weights/best.pt")
            cfg["video"].update(save_annotated=False, archive_dir=str(out/"evidence"))
            cfg["emergency"].update(bolna={"BOLNA_SIMULATION_MODE":"true"}, webhook_url=None)
            capture = cv2.VideoCapture
            def open_capture(path):
                cap = capture(path)
                if FUSION and Path(path).suffix.lower() == ".avi":
                    cap.grab()
                return cap
            with patch("src.pipeline.CollisionDetector", detector), patch("src.pipeline.cv2.VideoCapture", open_capture):
                alerts = AccidentDetectionPipeline(cfg).process_video(str(clip), str(out))
            results[arm].append(dict(video=clip.name, intervals=intervals, vehicle_count=count,
                                     kind=kind, alerts=alerts))
            (OUT/"comparison.json").write_text(json.dumps({k:dict(cases=v, metrics=None if UNLABELED else metrics(v))
                                                          for k,v in results.items()}, indent=2))
            print(arm, clip.name, [(a["timestamp_sec"],a["severity"]) for a in alerts], flush=True)

if __name__ == "__main__":
    experiment()
