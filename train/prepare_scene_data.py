"""Prepare research scene labels from DCSASS road-only clip annotations."""
import concurrent.futures
import csv
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path
import cv2
import numpy as np
from acquire_dcsass import Archive, ROOT

OUT=Path('D:/CCAI_Training/prepared/scene_cnn_v1')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    archive=Archive()
    entries={Path(e['name']).stem:e for e in archive.entries
             if e['name'].startswith('DCSASS Dataset/RoadAccidents/') and e['name'].endswith('.mp4')}
    groups=defaultdict(list); missing=[]
    # Dataset curation only, never inference rules. Contact-sheet review found
    # accident aftermath under normal labels, or unrelated indoor scenes.
    quarantine={'RoadAccidents024_x264':'Normal labels include crashed vehicles',
                'RoadAccidents076_x264':'Normal labels include fallen motorcycles and aftermath',
                'RoadAccidents107_x264':'Normal labels include overturned vehicle',
                'RoadAccidents080_x264':'Indoor scene outside traffic scope',
                'RoadAccidents103_x264':'Indoor scene outside traffic scope'}
    for name,category,label in csv.reader((ROOT/'subset/DCSASS Dataset/Labels/RoadAccidents.csv').open()):
        if name not in entries:
            missing.append(name); continue
        group=name.rsplit('_',1)[0]
        if group in quarantine: continue
        groups[(group,int(label))].append(entries[name])
    selected=[]
    for (group,label),items in sorted(groups.items()):
        # Fixed digest sampling, independent of model predictions and evaluation outcomes.
        for entry in sorted(items,key=lambda e:hashlib.sha256(e['name'].encode()).hexdigest())[:2]:
            selected.append((group,label,entry))
    def fetch(item):
        group,label,entry=item
        path=archive.fetch(entry)
        return dict(group=group,target=label,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    videos=[]; errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(fetch,item):item for item in selected}
        for future in concurrent.futures.as_completed(futures):
            try: videos.append(future.result())
            except Exception as exc: errors.append(dict(member=futures[future][2]['name'],error=str(exc)))
            if (len(videos)+len(errors))%20==0:
                print('Downloaded',len(videos),'failed',len(errors),flush=True)
    (OUT/'acquired_videos.json').write_text(json.dumps(videos,indent=2))
    parents={v['group']:v['group'] for v in videos}
    def find(g):
        while parents[g]!=g:
            parents[g]=parents[parents[g]]; g=parents[g]
        return g
    images=[]; hashes=[]; exact={}; rejected=[]
    for v in sorted(videos,key=lambda v:v['path']):
        cap=cv2.VideoCapture(v['path']); frames=[]
        while True:
            ok,frame=cap.read()
            if not ok: break
            frames.append(frame)
        fps=cap.get(cv2.CAP_PROP_FPS); cap.release()
        if len(frames)<16 or fps<=0:
            rejected.append(dict(path=v['path'],reason='Insufficient decoded frames or invalid FPS')); continue
        v.update(frames=len(frames),fps=fps)
        for index in sorted(set(np.linspace(0,len(frames)-1,3).astype(int))):
            frame=frames[index]; digest=hashlib.sha256(frame.tobytes()).hexdigest()
            if digest in exact:
                old=exact[digest]; parents[find(v['group'])]=find(old['group'])
                if old['target']!=v['target']:
                    old['conflict']=True
                continue
            small=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(32,32)).astype(np.float32)
            dct=cv2.dct(small)[:8,:8].flatten()[1:]
            bits=dct>np.median(dct)
            for other,other_group in hashes:
                if np.count_nonzero(bits!=other)<=6:
                    parents[find(v['group'])]=find(other_group)
            hashes.append((bits,v['group']))
            path=OUT/'images'/f'{Path(v["path"]).stem}_{index}.jpg'; path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(path),frame)
            row=dict(id=path.stem,image=str(path),target=v['target'],group=v['group'],
                     source_video=v['path'],frame=int(index),annotation='source clip label; weak frame label')
            images.append(row); exact[digest]=row
    grouped=defaultdict(list)
    for row in images:
        if not row.get('conflict'): grouped[find(row['group'])].append(row)
    totals=Counter(r['target'] for rs in grouped.values() for r in rs)
    counts={s:Counter() for s in ('train','val','test')}; group_splits={}
    ratios=dict(train=.7,val=.15,test=.15)
    for group,rs in sorted(grouped.items(),key=lambda item:(-len(item[1]),item[0])):
        amount=Counter(r['target'] for r in rs)
        split=min(ratios,key=lambda s:sum((counts[s][c]+amount[c])/(max(totals[c],1)*ratios[s]) for c in (0,1)))
        counts[split].update(amount); group_splits[group]=split
        for row in rs: row['split']=split
    eligible=[r for rs in grouped.values() for r in rs]
    for video in videos:
        video['split']=group_splits.get(find(video['group']),'quarantine')
    (OUT/'manifest.json').write_text(json.dumps(eligible,indent=2))
    (OUT/'videos.json').write_text(json.dumps(videos,indent=2))
    (OUT/'preparation_report.json').write_text(json.dumps(dict(counts=counts,groups=len(grouped),
        source_videos=len(parents),downloaded_clips=len(videos),missing_annotations=missing,
        errors=errors,rejected=rejected,quarantined_recordings=quarantine,camera_independent=False,
        license='CC BY-NC-SA 4.0',source='https://www.kaggle.com/datasets/mateohervas/dcsass-dataset',
        limitations=['Clip labels are not verified per-frame accident boundaries.',
        'Camera identities unavailable. Cross-source scene overlap remains possible.',
        'No subtype annotations. No claim of complete visual label verification.']),indent=2))
    print('PREPARED',dict(counts),len(grouped),'groups',flush=True)

if __name__=='__main__': main()
