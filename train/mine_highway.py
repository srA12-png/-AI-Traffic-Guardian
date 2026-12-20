"""Score extracted highway clips and export review sheets before using labels."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scene_cnn import SceneCNN

ROOT = Path("D:/CCAI_Training")
OUT = ROOT / "runs/highway_hard_negatives"
BASE = ROOT / "runs/scene_resnet18_dcsass_v1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    threshold = json.loads((BASE / "metrics.json").read_text())["validation"]["threshold"]
    model = SceneCNN(BASE / "best.pt", threshold)
    clips = sorted((ROOT / "raw/highway/extracted").rglob("*.avi"))
    days = sorted({p.name.split("x")[1][:8] for p in clips})
    if len(days) < 2:
        raise ValueError("Need two recording dates for a highway holdout")
    roles = {day: "train" for day in days}
    roles[days[-1]] = "test"
    (OUT / "reserved_dates.json").write_text(json.dumps(roles, indent=2))
    rows, sheets, seen = [], [], set()
    for clip in clips:
        digest = hashlib.sha256(clip.read_bytes()).hexdigest()
        row = dict(path=str(clip), group=clip.name.split("x")[1][:8],
                   sha256=digest)
        row["split"] = roles[row["group"]]
        rows.append(row)
        if digest in seen:
            row["status"] = "duplicate"
            continue
        seen.add(digest)
        cap = cv2.VideoCapture(str(clip))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.grab()  # Never decode or score the first frame.
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        row["decoded_after_skip"] = len(frames)
        if not frames or fps <= 0:
            row["status"] = "invalid"
            continue
        row["status"] = "decoded"
        row["fps"] = fps
        model.reset()
        indices = list(range(0, len(frames), max(1, round(fps / 5))))
        scores = [model.predict(frames[i], (i + 1) / fps) for i in indices]
        peak = max(range(len(scores)), key=lambda i: scores[i]["accident_probability"])
        row["peak"] = scores[peak]["accident_probability"]
        row["candidate"] = any(s["sustained_scene_candidate"] for s in scores)
        if row["split"] != "train":
            continue
        path = OUT / (clip.stem + ".jpg")
        cv2.imwrite(str(path), frames[indices[peak]])
        row["image"] = str(path)
        strip = np.hstack([cv2.resize(frames[i], (120, 86))
                          for i in np.linspace(0, len(frames)-1, 5).astype(int)])
        cv2.putText(strip, f"{clip.stem} {row['peak']:.3f}", (3, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
        if row["candidate"]:
            sheets.append((row["peak"], strip))
    for i in range(0, len(sheets), 12):
        subset = sorted(sheets, key=lambda item: -item[0])[i:i+12]
        cv2.imwrite(str(OUT / f"review_{i//12:02}.jpg"), np.vstack([s for _, s in subset]))
    (OUT / "highway.json").write_text(json.dumps(rows, indent=2))
    print(roles, Counter((r["split"], r["status"], r.get("candidate")) for r in rows), flush=True)


if __name__ == "__main__":
    main()
