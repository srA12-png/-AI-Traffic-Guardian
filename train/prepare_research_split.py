"""Build a research split from the audited CCTV export."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import yaml

root = Path("D:/CCAI_Training")
rows = json.loads((root / "prepared/cctv/manifest.json").read_text())
pairs = json.loads((root / "audit/cctv_near_duplicates.json").read_text())
parents = {r["id"]: r["id"] for r in rows}

def find(key):
    while parents[key] != key:
        parents[key] = parents[parents[key]]
        key = parents[key]
    return key

for pair in pairs:
    parents[find(pair["a"])] = find(pair["b"])

groups = defaultdict(list)
excluded = {}
for row in rows:
    key = row["id"]
    if not row["bbox_valid"] or row["label_conflict"] or not row["annotations"]:
        excluded[key] = "Invalid, conflicting or missing source annotation"
    else:
        groups[find(key)].append(row)

out = root / "training/cctv_research_v1"
out.mkdir(parents=True, exist_ok=True)
counts = Counter()
split_ids = {}
ordered = sorted(groups.values(), key=lambda g: (-len(g), hashlib.sha256(g[0]["id"].encode()).hexdigest()))
targets = dict(train=.70, val=.15, test=.15)
for group in ordered:
    split = min(targets, key=lambda s: (counts[s]+len(group))/targets[s])
    for row in group:
        for name, field in (("images", "image"), ("labels", "label")):
            src = Path(row[field])
            dest = out / name / split / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                os.link(src, dest)
        split_ids[row["id"]] = split
    counts[split] += len(group)
for pair in pairs:
    if pair["a"] in split_ids and pair["b"] in split_ids:
        assert split_ids[pair["a"]] == split_ids[pair["b"]]
coverage = {split: dict(Counter(str(box[0]) for row in rows if split_ids.get(row["id"]) == split for box in row["annotations"])) for split in targets}
assert all(set(c) == {"0", "1"} for c in coverage.values())
(out / "split_manifest.json").write_text(json.dumps(dict(splits=split_ids, counts=counts, boxes=coverage, groups=len(groups), largest_group=len(ordered[0]), excluded=excluded, camera_independent=False), indent=2))
(out / "dataset.yaml").write_text(yaml.safe_dump(dict(path=out.as_posix(), train="images/train", val="images/val", test="images/test", names={0:"accident", 1:"non_accident"})))
print(dict(counts), coverage, len(groups), len(ordered[0]), len(excluded))
