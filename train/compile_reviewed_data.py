"""Compile only reviewed records with explicit source identities into YOLO splits."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import shutil
import yaml


def source_splits(records):
    """Union by BOTH camera and recording, then allocate whole connected groups."""
    parents=list(range(len(records)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    owners={}
    for i,r in enumerate(records):
        for field in ('camera_id','original_video_id'):
            if not r.get(field):raise ValueError(f'Missing {field}: {r.get("id")}')
            key=(field,r[field])
            if key in owners:parents[find(i)]=find(owners[key])
            owners[key]=i
    groups=collections.defaultdict(list)
    for i,r in enumerate(records):groups[find(i)].append(r)
    if len(groups)<3:raise ValueError('At least three independent camera/recording groups required for train/validation/test.')
    ordered=sorted(groups.values(),key=lambda g:hashlib.sha256('|'.join(sorted(r['id'] for r in g)).encode()).hexdigest())
    n=len(ordered);val=max(1,round(n*.15));test=max(1,round(n*.15))
    result={}
    for i,g in enumerate(ordered):
        split='test' if i<test else 'validation' if i<test+val else 'train'
        for r in g:result[r['id']]=split
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='D:/CCAI_Training')
    p.add_argument('--review-csv',required=True,help='id,camera_id,original_video_id,visual_review; source/review claims must be verified')
    args=p.parse_args();root=Path(args.root).resolve()
    if root.drive.upper()!='D:':raise ValueError('All training data must remain on D:')
    manifest=json.loads((root/'prepared/cctv/manifest.json').read_text())
    with Path(args.review_csv).open(newline='') as f:review={r['id']:r for r in csv.DictReader(f)}
    eligible=[]
    for row in manifest:
        row.update(review.get(row['id'],{}))
        if row.get('visual_review')=='verified' and row.get('bbox_valid') and not row.get('label_conflict'):
            eligible.append(row)
    if not eligible:raise ValueError('No verified source-linked records. Training is blocked rather than using invented identities or labels.')
    splits=source_splits(eligible)
    # Near duplicates must not cross source-disjoint splits, including flips.
    for pair in json.loads((root/'audit/cctv_near_duplicates.json').read_text()):
        if pair['a'] in splits and pair['b'] in splits and splits[pair['a']]!=splits[pair['b']]:
            raise ValueError('Near-duplicate leakage across reviewed source groups: '+str(pair))
    out=root/'training/detection';out.mkdir(parents=True,exist_ok=True)
    for r in eligible:
        split=splits[r['id']]
        for kind,key in [('images','image'),('labels','label')]:
            src=Path(r[key]);dest=out/kind/split/src.name
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    for split in ('train','validation','test'):
        counts=collections.Counter(c for r in eligible if splits[r['id']]==split for c,*_ in r['annotations'])
        if not counts[0] or not counts[1]:raise ValueError('Each split needs both annotated categories; dataset.yaml not emitted.')
    (out/'dataset.yaml').write_text(yaml.safe_dump(dict(path=str(out),train='images/train',val='images/validation',test='images/test',names={0:'accident',1:'non_accident'})))
    (out/'split_manifest.json').write_text(json.dumps(splits,indent=2))
    print('Prepared',len(eligible),'source-disjoint reviewed records at',out)

if __name__=='__main__':main()
