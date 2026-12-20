"""Offline full-video accident-model audit. This tool has no notification integration."""
import argparse
import json
from pathlib import Path
import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = YOLO(str(args.checkpoint))
    accident_classes = [key for key, name in model.names.items() if name.lower() == "accident"]
    if not accident_classes:
        raise ValueError("Checkpoint lacks an accident class")
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError("Video could not be opened")
    args.output.mkdir(parents=True, exist_ok=True)
    index = 0
    candidates = 0
    try:
        with (args.output / "raw_candidates.jsonl").open("w", encoding="utf-8") as out:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = model.predict(frame, classes=accident_classes, conf=.1, verbose=False)[0]
                boxes = result.boxes.data.cpu().tolist()
                candidates += bool(boxes)
                out.write(json.dumps(dict(frame=index+1, timestamp_sec=index/fps,
                                          predictions=boxes, classes=model.names))+"\n")
                index += 1
        (args.output / "summary.json").write_text(json.dumps(dict(
            source=str(args.video.resolve()), checkpoint=str(args.checkpoint.resolve()),
            frames=index, candidate_frames=candidates,
            note="Raw proposals at a diagnostic threshold. No incident confirmation or accuracy claim."
        ), indent=2))
    finally:
        cap.release()


if __name__ == "__main__":
    main()
