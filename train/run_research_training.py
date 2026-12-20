"""Train and evaluate an isolated CCTV research candidate."""
import json
import os
from pathlib import Path

root = Path("D:/CCAI_Training")
for name, folder in {"TEMP":"temp","TMP":"temp","TORCH_HOME":"torch_cache",
                     "HF_HOME":"hf_cache","YOLO_CONFIG_DIR":"yolo_config",
                     "MPLCONFIGDIR":"matplotlib_cache"}.items():
    path = root / folder
    path.mkdir(exist_ok=True)
    os.environ[name] = str(path)
os.environ["BOLNA_SIMULATION_MODE"] = "true"

import torch
from ultralytics import YOLO, settings

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
settings.update({"weights_dir": str(root / "weights"), "runs_dir": str(root / "runs")})
weights = root / "weights"
weights.mkdir(exist_ok=True)
os.chdir(weights)
data = str(root / "training/cctv_research_v1/dataset.yaml")
model = YOLO("yolo11n.pt")
for batch in (4, 2, 1):
    try:
        model.train(data=data, imgsz=640, batch=batch, epochs=50, device=0,
                    amp=True, patience=10, save=True, save_period=5, workers=0,
                    cache=False, plots=False, project=str(root / "runs"),
                    name=f"cctv_research_batch{batch}", seed=42)
        break
    except torch.cuda.OutOfMemoryError:
        if batch == 1:
            raise
        torch.cuda.empty_cache()
        model = YOLO("yolo11n.pt")
candidate = YOLO(str(model.trainer.best))
metrics = candidate.val(data=data, split="test", imgsz=640, batch=2, device=0,
                        workers=0, plots=False, project=str(root / "runs"), name="cctv_research_test")
index = list(metrics.box.ap_class_index).index(0)
precision, recall, ap50, ap = map(float, metrics.box.class_result(index))
result = dict(checkpoint=str(model.trainer.best), precision=precision, recall=recall,
              f1=2*precision*recall/max(precision+recall, 1e-12), ap50=ap50, ap50_95=ap)
Path(model.trainer.save_dir, "held_out_metrics.json").write_text(json.dumps(result, indent=2))
print(result, flush=True)
