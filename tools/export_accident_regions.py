"""Export unassociated predictions from the accident checkpoint for offline diagnosis."""
import json
import sys
from pathlib import Path
import cv2
from ultralytics import YOLO

root = Path("D:/CCAI_Training")
out = root / "runs/region_debug"
out.mkdir(parents=True, exist_ok=True)
checkpoint = root / "runs/cctv_research_batch4/weights/best.pt"
model = YOLO(str(checkpoint))
print(model.ckpt_path, model.names, flush=True)
video_root = Path.home() / "Desktop/CCAI Videos"
for name in sys.argv[1:] or ["video101", "video102", "video104", "video124", "video147", "video111"]:
    cap = cv2.VideoCapture(str(video_root / (name + ".mp4")))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise RuntimeError(f"Cannot open {name}")
    try:
        with (out / (name + ".jsonl")).open("w") as stream:
            index = 0
            while cap.grab():
                index += 1
                if (index-1) % max(1,round(fps/10)):
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                result = model.predict(frame, conf=.10, device=0, verbose=False)[0]
                boxes = [dict(bbox=row[:4], confidence=row[4], class_id=int(row[5]),
                              class_name=result.names[int(row[5])]) for row in result.boxes.data.cpu().tolist()]
                stream.write(json.dumps(dict(frame=index, seconds=(index-1)/fps, boxes=boxes))+"\n")
    finally:
        cap.release()
    print(name, index, flush=True)
