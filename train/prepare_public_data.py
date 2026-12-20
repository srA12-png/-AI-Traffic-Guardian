"""Lossless annotation conversion and leakage audit; unknown sources stay quarantined.

Never treat proximity, motion or model guesses as ground-truth labels.
"""
import collections
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq

ROOT=Path('D:/CCAI_Training')


def safe_extract(z, target, predicate=lambda name:True):
    target.mkdir(parents=True,exist_ok=True)
    base=target.resolve()
    total=sum(x.file_size for x in z.infolist() if predicate(x.filename))
    if shutil.disk_usage(base).free<total+10*1024**3:
        raise RuntimeError('Extraction would consume disk reserve')
    for member in z.infolist():
        if not predicate(member.filename):continue
        dest=(base/member.filename).resolve()
        if not dest.is_relative_to(base):raise ValueError('Unsafe archive path')
        if member.is_dir():continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with z.open(member) as source,dest.open('wb') as output:
            shutil.copyfileobj(source,output,1024*1024)


def visual_hash(im):
    gray=np.array(im.convert('L').resize((32,32)))
    transformed=cv2.dct(gray.astype(np.float32))[:8,:8]
    vals=transformed.flatten()[1:]
    bits=vals>np.median(vals)
    return int(''.join('1' if b else '0' for b in bits),2)


def main():
    out=ROOT/'prepared/cctv';(out/'images').mkdir(parents=True,exist_ok=True)
    (out/'labels').mkdir(exist_ok=True)
    audit=ROOT/'audit';audit.mkdir(exist_ok=True)
    rows=[];seen={};duplicates=[];errors=[];classes=collections.Counter();hashes=[]
    for parquet in sorted((ROOT/'raw/cctv').glob('*.parquet')):
        split=parquet.name.split('-')[0]
        pf=pq.ParquetFile(parquet)
        for batch in pf.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                image=row['image'];raw=image['bytes']
                im=Image.open(io.BytesIO(raw)).convert('RGB');w,h=im.size
                # Pixel hash removes exact duplicates even with different encodings.
                digest=hashlib.sha256(im.tobytes()).hexdigest()
                boxes=row['objects']['bbox'];labels=row['objects']['category']
                annotations=sorted([(int(c),*[float(v) for v in box]) for c,box in zip(labels,boxes)])
                if digest in seen:
                    previous=rows[seen[digest]]
                    conflict=previous['annotations']!=[list(a) for a in annotations]
                    duplicates.append(dict(hash=digest,split=split,original=previous['id'],label_conflict=conflict))
                    if conflict:previous['label_conflict']=True
                    continue
                idx=len(rows);seen[digest]=idx
                name=f'cctv_{idx:05d}';lines=[];invalid=[]
                if len(boxes)!=len(labels):invalid.append('box/category length mismatch')
                for c,box in zip(labels,boxes):
                    x,y,bw,bh=map(float,box)
                    if c not in (0,1) or not np.all(np.isfinite(box)) or min(bw,bh)<=0 or min(x,y)<0 or x+bw>w+.01 or y+bh>h+.01:
                        invalid.append(dict(category=c,bbox=box));continue
                    lines.append(f'{c} {(x+bw/2)/w:.8f} {(y+bh/2)/h:.8f} {bw/w:.8f} {bh/h:.8f}')
                    classes[str(c)]+=1
                record=dict(id=name,sha256_pixels=digest,supplied_split=split,image_source_path=image.get('path'),
                    original_video_id=None,camera_id=None,split='quarantine',
                    quarantine_reason='Original recording and camera identifiers absent; cannot verify source-disjoint split.',
                    annotations=[list(a) for a in annotations],label_conflict=False,
                    bbox_valid=not invalid,visual_review='pending',image=str(out/'images'/f'{name}.png'),
                    label=str(out/'labels'/f'{name}.txt'))
                if invalid:errors.append(dict(id=name,errors=invalid))
                im.save(record['image'])
                Path(record['label']).write_text('\n'.join(lines)+'\n' if lines else '')
                hashes.append((visual_hash(im),visual_hash(ImageOps.mirror(im))))
                rows.append(record)
    # Include mirrored and brightness-equivalent images in leakage candidates.
    near=[]
    for i,(normal,flipped) in enumerate(hashes):
        for j in range(i):
            distance=min((normal^hashes[j][0]).bit_count(),(flipped^hashes[j][0]).bit_count())
            if distance<=5:
                near.append(dict(a=rows[j]['id'],b=rows[i]['id'],hamming=distance,
                                 crosses_supplied_split=rows[j]['supplied_split']!=rows[i]['supplied_split']))
    (out/'manifest.json').write_text(json.dumps(rows,indent=2))
    (audit/'cctv_duplicates.json').write_text(json.dumps(duplicates,indent=2))
    (audit/'cctv_near_duplicates.json').write_text(json.dumps(near,indent=2))
    (audit/'cctv_invalid_annotations.json').write_text(json.dumps(errors,indent=2))
    for page,start in enumerate(range(0,min(len(rows),120),30)):
        sheet=Image.new('RGB',(1000,6*175),'white')
        for k,row in enumerate(rows[start:start+30]):
            im=cv2.imread(row['image'])
            for c,x,y,w,h in row['annotations']:
                cv2.rectangle(im,(round(x),round(y)),(round(x+w),round(y+h)),(0,0,255) if c==0 else (0,180,0),2)
            cv2.putText(im,row['id'],(5,20),0,.6,(0,255,255),2)
            thumb=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));thumb.thumbnail((200,175))
            sheet.paste(thumb,((k%5)*200,(k//5)*175))
        sheet.save(audit/f'cctv_review_{page:02d}.jpg')
    # No source IDs are invented and no split is silently randomized.
    (out/'README.txt').write_text('YOLO labels: 0 accident, 1 non_accident. All images remain quarantined until camera/video grouping and label review are complete. No trainable dataset.yaml is emitted. Frames are not temporal samples.\n')
    stats=dict(unique_images=len(rows),exact_duplicates_removed=len(duplicates),
        supplied_splits=dict(collections.Counter(r['supplied_split'] for r in rows)),
        bounding_boxes=dict(classes),invalid_images=len(errors),
        near_duplicate_pairs=len(near),cross_split_near_duplicate_pairs=sum(r['crosses_supplied_split'] for r in near),
        eligible_training_images=0,missing_metadata=['original_video_id','camera_id'],
        supported_classes=['accident','non_accident'],
        unsupported_subtype_labels=['rollover','motorcycle_accident','multi_vehicle_accident'],
        visual_annotation_review='contact sheets generated; full review pending')
    (audit/'cctv_statistics.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2),flush=True)
    highway=ROOT/'prepared/highway'
    with zipfile.ZipFile(ROOT/'raw/highway/highway.zip') as z:
        safe_extract(z,highway,lambda n:n.endswith('.avi') or n in ['README_TRAFFICDB','info.txt','ImageMaster','EvalSet_train','EvalSet_test'])
    videos=[];seen={}
    for video in sorted(highway.rglob('*.avi')):
        with video.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        cap=cv2.VideoCapture(str(video));fps=cap.get(5);n=int(cap.get(7));ok,frame=cap.read();ok,frame=cap.read();cap.release()
        duplicate=seen.get(digest);seen[digest]=str(video)
        videos.append(dict(path=str(video),sha256=digest,duplicate_of=duplicate,camera_id='UCSD_I5_S188_south_cctv052',
            original_video_id=video.stem,source_class='traffic_density_only',accident_label=None,
            split='unassigned_single_camera',fps=fps,frames=n,start_frame=2,decodable=bool(ok),
            review_status='accident_absence_unverified',note='Traffic-density labels do not certify absence of accidents.'))
    (highway/'temporal_manifest.json').write_text(json.dumps(videos,indent=2))
    print('HIGHWAY',len(videos),'clips','cameras',1,'exact_duplicates',sum(v['duplicate_of'] is not None for v in videos),flush=True)

if __name__=='__main__':main()
