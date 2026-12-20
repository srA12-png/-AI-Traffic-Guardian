"""Offline trial with simulated calls and the dashboard's rollover checkpoint."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["CCAI_FORCE_SIMULATION"] = "1"
os.environ["BOLNA_SIMULATION_MODE"] = "true"

import cv2
import torch
import yaml
from ultralytics import YOLO

from src.collision_detector import CollisionDetector
from src.pipeline import AccidentDetectionPipeline
from src.occluded_motorcycle import OccludedMotorcycle

ROOT = Path("D:/CCAI_Training")
OUT = ROOT / "runs/occluded_motorcycle_trial"
CHECKPOINT = ROOT / "runs/cctv_research_batch4/weights/best.pt"


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model = YOLO(str(CHECKPOINT))

    class TrialDetector(CollisionDetector):
        def __init__(self, config, fps):
            super().__init__(config, fps)
            self.recovery = OccludedMotorcycle(fps)

        def detect_collisions(self, objects, frame_idx=0, frame=None):
            events = super().detect_collisions(objects, frame_idx, frame)
            regions = []
            if (self.recovery.pending and not self.recovery.reported
                    and (frame_idx-1) % max(1, round(self.fps/12)) == 0):
                prediction = model.predict(frame, classes=[0], conf=.45, device=0, verbose=False)[0]
                regions = [dict(bbox=b[:4], confidence=b[4], class_id=int(b[5]))
                           for b in prediction.boxes.data.cpu().tolist()]
            recovered = self.recovery.update(frame_idx, objects, regions, self.camera_unstable)
            if recovered and not events:
                events.append(recovered)
            return events

    desktop = Path.home() / "Desktop/CCAI Videos"
    clips = [desktop / "video124.mp4", Path("data/demo/parked-bikes.mp4"),
             Path("output/upgrade_validation/controls/normal-traffic.mp4"),
             Path("output/upgrade_validation/controls/crowd-and-passing.mp4"),
             desktop / "video111.mp4"]
    results = []
    for path in clips:
        cfg = yaml.safe_load(Path("config/config.yaml").read_text())
        out = OUT / path.stem
        cfg["detection"]["device"] = 0
        cfg["collision"]["rollover_checkpoint"] = str(CHECKPOINT)
        cfg["video"].update(save_annotated=False, archive_dir=str(out / "evidence"), diagnostics=True)
        cfg["emergency"].update(bolna={"BOLNA_SIMULATION_MODE": "true"}, webhook_url=None)
        with patch("src.pipeline.CollisionDetector", TrialDetector):
            alerts = AccidentDetectionPipeline(cfg).process_video(str(path), str(out))
        results.append(dict(video=path.name, alerts=alerts))
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
        print(path.name, [(a["timestamp_sec"], a["details"]["trigger"]) for a in alerts], flush=True)


if __name__ == "__main__":
    main()
