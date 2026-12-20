"""Add only reviewed mining examples to the original recording-grouped split."""
import json
from pathlib import Path
import sys

ROOT = Path("D:/CCAI_Training")
MINED = ROOT / "runs/highway_hard_negatives"

reviewed = set(sys.argv[1:])
rows = json.loads((ROOT / "prepared/scene_cnn_v1/manifest.json").read_text())
selected = set()
for clip in json.loads((MINED / "highway.json").read_text()):
    name = Path(clip["path"]).stem
    if name not in reviewed:
        continue
    if clip["split"] != "train" or not clip.get("candidate"):
        raise ValueError(f"Ineligible hard negative: {name}")
    rows.append(dict(id=name, group="highway_" + clip["group"], target=0,
                     split="train", image=clip["image"]))
    selected.add(name)
if not selected or selected != reviewed:
    raise ValueError("Missing reviewed clips")
(MINED / "tuning_manifest.json").write_text(json.dumps(rows, indent=2))
print(f"Added {len(selected)} reviewed hard negatives")
