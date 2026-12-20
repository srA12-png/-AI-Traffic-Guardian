"""Compare scene candidates on identical clips without running dispatch."""
import json
from pathlib import Path
import sys

import cv2
from PIL import Image
import torch

from train_scene_cnn import metrics
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scene_cnn import SceneCNN

ROOT = Path("D:/CCAI_Training")
RUNS = ROOT / "runs"
OUT = RUNS / "highway_hard_negatives"


@torch.inference_mode()
def evaluate(model, path, skip):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if skip:
        cap.grab()
    samples, frames, times = [], [], []

    def flush():
        if not frames:
            return
        batch = torch.stack(frames).to(model.device)
        probabilities = model.model(batch).softmax(1)[:, 1].cpu().tolist()
        samples.extend(zip(times, probabilities))
        frames.clear()
        times.clear()

    index = int(skip)
    stride = max(1, round(fps / 5))
    while fps > 0:
        ok = cap.grab()
        if not ok:
            break
        if (index-int(skip)) % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                frames.append(model.transform(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
                times.append(index / fps)
                if len(frames) == 16:
                    flush()
        index += 1
    cap.release()
    flush()
    if not samples:
        raise ValueError(f"No frames scored: {path}")
    first = next((samples[i][0] for i in range(2, len(samples))
                  if samples[i][0] - samples[i-2][0] <= 1.1
                  and all(p >= model.threshold for _, p in samples[i-2:i+1])), None)
    return dict(candidate=first is not None, peak=max(p for _, p in samples),
                first_candidate_sec=first)


def main():
    models = {}
    for key, name in (("original", "scene_resnet18_dcsass_v1"),
                      ("tuned", "scene_resnet18_highway_v1")):
        run = RUNS / name
        threshold = json.loads((run / "metrics.json").read_text())["validation"]["threshold"]
        models[key] = SceneCNN(run / "best.pt", threshold)
        if key == "original":
            sweep = json.loads((run / "validation_thresholds.json").read_text())
            matched = max(sweep, key=lambda m: ((m["recall"] + 1-m["false_positive_rate"])/2,
                                                m["f1"]))
            models["original_recalibrated"] = SceneCNN(run / "best.pt", matched["threshold"])
    source = json.loads((ROOT / "prepared/scene_cnn_v1/videos.json").read_text())
    cases = [(Path(r["path"]), r["target"], "held_out_dcsass") for r in source if r["split"] == "test"]
    desktop = Path.home() / "Desktop/CCAI Videos"
    cases += [(desktop / f"video{n}.mp4", 1, "known_crashes") for n in (101, 102, 104, 124, 147)]
    cases += [(Path("data/demo/parked-bikes.mp4"), 0, "parked_bikes")]
    highway = json.loads((OUT / "highway.json").read_text())
    previous_controls = {"cctv052x2004080607x01840", "cctv052x2004080612x00006",
                         "cctv052x2004080617x00071"}
    for row in highway:
        if row["split"] != "test" or row["status"] != "decoded":
            continue
        path = Path(row["path"])
        reviewed = path.stem in previous_controls
        cases.append((path, 0 if reviewed else None,
                      "reviewed_highway" if reviewed else "unlabeled_highway"))
    rows = []
    for path, target, suite in cases:
        row = dict(path=str(path), target=target, suite=suite)
        for key, model in models.items():
            row[key] = evaluate(model, path, path.suffix.lower() == ".avi")
        rows.append(row)
    comparison = {}
    for suite in sorted({r["suite"] for r in rows}):
        subset = [r for r in rows if r["suite"] == suite]
        comparison[suite] = {}
        for key in models:
            flags = [r[key]["candidate"] for r in subset]
            summary = dict(clips=len(flags), candidates=sum(flags))
            if all(r["target"] is not None for r in subset):
                summary.update(metrics([r["target"] for r in subset], flags, .5))
            comparison[suite][key] = summary
    (OUT / "video_comparison.json").write_text(json.dumps(dict(summary=comparison, clips=rows), indent=2))
    print(json.dumps(comparison), flush=True)


if __name__ == "__main__":
    main()
