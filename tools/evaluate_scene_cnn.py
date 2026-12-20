"""Compare independent CNN scene candidates, YOLO regions and current baseline."""
import os
os.environ['CCAI_FORCE_SIMULATION']='1'
os.environ['BOLNA_SIMULATION_MODE']='true'
os.environ['YOLO_CONFIG_DIR']='D:/CCAI_Training/yolo_config'
import json
import sys
from pathlib import Path
import cv2
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.scene_cnn import SceneCNN
from src.pipeline import AccidentDetectionPipeline
from ultralytics import YOLO
from train.train_scene_cnn import metrics

ROOT=Path('D:/CCAI_Training')
OUT=ROOT/'runs/scene_video_validation_v1'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    run=ROOT/'runs/scene_resnet18_dcsass_v1'
    threshold=json.loads((run/'metrics.json').read_text())['validation']['threshold']
    cnn=SceneCNN(run/'best.pt',threshold)
    detector=YOLO(str(ROOT/'runs/cctv_research_batch4/weights/best.pt'))
    source=json.loads((ROOT/'prepared/scene_cnn_v1/videos.json').read_text())
    cases=[dict(path=v['path'],target=v['target'],group=v['group'],suite='held_out_source_clips')
           for v in source if v['split']=='test']
    desktop=Path.home()/'Desktop/CCAI Videos'
    cases += [dict(path=str(desktop/f'video{i}.mp4'),target=1,group=f'dev{i}',suite='previous_development')
              for i in (101,102,104,124,147)]
    cases += [dict(path=str(Path('data/demo/parked-bikes.mp4').resolve()),target=0,
                   group='parked',suite='previous_development')]
    # No label assigned to the still-unreviewed video111 or arbitrary traffic videos.
    results=[]
    for index,case in enumerate(cases):
        path=Path(case['path'])
        if not path.exists():continue
        folder=OUT/f'{index:03d}_{path.stem}';folder.mkdir(exist_ok=True)
        cnn.reset(); cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0:raise ValueError('Invalid video FPS')
        frame_id=0; samples=[]; region_history=[]; cnn_event=False; region_event=False
        while True:
            ok,frame=cap.read()
            if not ok:break
            if frame_id%max(1,round(fps/5))==0:
                row=cnn.predict(frame,frame_id/fps)
                prediction=detector.predict(frame,conf=.05,device=0,verbose=False)[0]
                boxes=[dict(class_id=int(b.cls.item()),confidence=float(b.conf.item()),bbox=b.xyxy[0].tolist())
                       for b in prediction.boxes if int(b.cls.item())==0]
                region_history.append(any(b['confidence']>=.5 for b in boxes))
                row['accident_regions']=boxes
                row['yolo_sustained_candidate']=len(region_history)>=3 and all(region_history[-3:])
                cnn_event |= row['sustained_scene_candidate']; region_event |= row['yolo_sustained_candidate']
                samples.append(row)
                if row['sustained_scene_candidate'] and not (folder/'scene_candidate.jpg').exists():
                    cv2.imwrite(str(folder/'scene_candidate.jpg'),frame)
            frame_id+=1
        cap.release()
        (folder/'frame_predictions.json').write_text(json.dumps(samples,indent=2))
        cfg=yaml.safe_load(Path('config/config.yaml').read_text())
        cfg['video'].update(save_annotated=False,archive_dir=str(folder/'baseline_evidence'))
        cfg['emergency'].update(bolna={'BOLNA_SIMULATION_MODE':'true'},webhook_url=None)
        alerts=AccidentDetectionPipeline(cfg).process_video(str(path),str(folder/'baseline'))
        row=dict(**case,cnn_candidate=cnn_event,yolo_candidate=region_event,baseline_event=bool(alerts),
                 baseline_alerts=alerts,samples=len(samples))
        results.append(row);(OUT/'results.json').write_text(json.dumps(results,indent=2))
        print(path.name,case['target'],cnn_event,region_event,bool(alerts),flush=True)
    summary={}
    for suite in sorted({r['suite'] for r in results}):
        selected=[r for r in results if r['suite']==suite]
        summary[suite]={name:metrics([r['target'] for r in selected],[float(r[name]) for r in selected],.5)
                        for name in ('cnn_candidate','yolo_candidate','baseline_event')}
    summary['limitations']=['Clip-level presence evaluation, not event boundary/localization accuracy.',
        'CNN candidates are not confirmed localized accidents and are not dispatched.',
        'YOLO candidate threshold fixed at .5; CNN threshold selected on validation only.',
        'DCSASS test recording groups held out from CNN training, but overlap with earlier YOLO training is unknown.',
        'Previously used development videos are not unseen tests.',
        'Source labels remain weak; short clips may omit pre-impact motion needed by baseline.',
        'Production not modified because image CNN false-positive performance failed acceptance.']
    (OUT/'comparison.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
