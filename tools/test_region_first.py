"""Run region-first replay through the real evidence and simulated notification path."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.pop("EMERGENCY_WEBHOOK_URL", None)
os.environ["BOLNA_SIMULATION_MODE"] = "true"
from tools.evaluate_accidents import CASES, metrics
from tools.region_first_detector import RegionFirstDetector
from src.pipeline import AccidentDetectionPipeline

root = Path("D:/CCAI_Training/runs/region_debug")
videos = Path.home() / "Desktop/CCAI Videos"
cases = [(videos / name, intervals, count, kind) for name, intervals, count, kind in CASES]
cases.extend((p, [], 0, "negative") for p in (Path("data/demo/parked-bikes.mp4"),
    Path("output/upgrade_validation/controls/normal-traffic.mp4"),
    Path("output/upgrade_validation/controls/crowd-and-passing.mp4")))
cases.extend((p, [], 0, "sample_reviewed_normal") for p in [
    Path("D:/CCAI_Training/prepared/highway/video") / f"cctv052x{suffix}.avi"
    for suffix in ("2004080516x01648", "2004080607x01840", "2004080612x00006", "2004080617x00071")])
unseen = "--additional-clip" in sys.argv
if unseen:
    cases = [(videos / "video111.mp4", [], None, "unscored")]
controls = "--controls" in sys.argv
if controls:
    cases = cases[5:]
targeted = "--targeted" in sys.argv
if targeted:
    cases = cases[:5]
diagnostic = "--miss-diagnostics" in sys.argv
if diagnostic:
    saved = max(Path("output/demo_runs").glob("*/upload_video104.mp4"), key=lambda p:p.stat().st_mtime)
    cases = [(saved, CASES[2][1], 1, "rollover"), (videos/"video124.mp4", CASES[3][1], 2, "collision")]
rows = []
for clip, intervals, count, kind in cases:
    raw = root / (clip.stem.removeprefix("upload_") + ".jsonl") if not diagnostic else root / (clip.stem + ".jsonl")
    predictions = {}
    if raw.exists():
        predictions = {row["frame"]:row["boxes"] for row in map(json.loads, raw.read_text().splitlines())}
    else:
        from ultralytics import YOLO
        import cv2
        model = YOLO("D:/CCAI_Training/runs/cctv_research_batch4/weights/best.pt")
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame = 0
        try:
            while cap.grab():
                frame += 1
                if (frame-1) % max(1,round(fps/10)):
                    continue
                ok, image = cap.retrieve()
                if ok:
                    result = model.predict(image, conf=.25, device=0, verbose=False)[0]
                    predictions[frame] = [dict(bbox=b[:4],confidence=b[4],class_id=int(b[5]))
                                          for b in result.boxes.data.cpu().tolist()]
        finally:
            cap.release()
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    config["detection"]["device"] = 0
    config["emergency"].update(bolna={"BOLNA_SIMULATION_MODE":"true"}, webhook_url=None)
    out = root / ("combined_v2" if targeted or controls or unseen else "combined") / clip.stem
    if diagnostic:
        out = root / "miss_diagnostics" / clip.stem
    config["video"].update(save_annotated=False, archive_dir=str(out/"evidence"), diagnostics=diagnostic)
    class Detector(RegionFirstDetector):
        def __init__(self, cfg, fps):
            super().__init__(cfg, fps, predictions)
    if unseen:
        baseline_out = root / "additional_baseline" / clip.stem
        config["video"]["archive_dir"] = str(baseline_out/"evidence")
        if not (baseline_out/"analysis.json").exists():
            AccidentDetectionPipeline(config).process_video(str(clip), str(baseline_out))
        config["video"]["archive_dir"] = str(out/"evidence")
    with patch("src.pipeline.CollisionDetector", Detector):
        alerts = AccidentDetectionPipeline(config).process_video(str(clip), str(out))
    rows.append(dict(video=clip.name, intervals=intervals, vehicle_count=count,kind=kind,alerts=alerts))
    report = dict(cases=rows, metrics=None if unseen else metrics(rows))
    (root/("miss_diagnostics.json" if diagnostic else "additional_v2.json" if unseen else "controls_v2.json" if controls else "combined_v2.json" if targeted else "combined.json")).write_text(json.dumps(report,indent=2))
    print(clip.name, [(a["timestamp_sec"],a["severity"],a["details"]["accident_type"]) for a in alerts], flush=True)
