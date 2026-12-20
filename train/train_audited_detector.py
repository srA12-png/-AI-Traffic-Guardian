"""Training is permitted only after audited source-disjoint data preparation."""
import argparse
import json
import os
from pathlib import Path
import yaml


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--root',default='D:/CCAI_Training')
    p.add_argument('--weights',default='yolo11s.pt')
    p.add_argument('--epochs',type=int,default=30)
    args=p.parse_args()
    root=Path(args.root).resolve();data=Path(args.data).resolve()
    if root.drive.upper()!='D:' or not data.is_relative_to(root):
        raise ValueError('Training data, outputs and caches must be under D:/CCAI_Training')
    for name,sub in {'HF_HOME':'hf_cache','TORCH_HOME':'torch_cache','TEMP':'temp','TMP':'temp',
                     'YOLO_CONFIG_DIR':'yolo_config','MPLCONFIGDIR':'matplotlib_cache','XDG_CACHE_HOME':'cache'}.items():
        folder=root/sub;folder.mkdir(parents=True,exist_ok=True);os.environ[name]=str(folder)
    os.environ['BOLNA_SIMULATION_MODE']='true'
    cfg=yaml.safe_load(data.read_text())
    if set(cfg['names'].values())!={'accident','non_accident'}:raise ValueError('Unexpected training categories')
    split_manifest=data.parent/'split_manifest.json'
    if not split_manifest.exists():raise ValueError('Missing reviewed source-disjoint split manifest')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA PyTorch required for this laptop training profile. Production environment has not been replaced.')
    from ultralytics import YOLO
    weights=Path(args.weights).resolve()
    if not weights.is_file():raise ValueError('Provide a verified local transfer-learning checkpoint')
    model=YOLO(str(weights))
    model.train(data=str(data),epochs=args.epochs,imgsz=512,batch=2,workers=0,device=0,
                amp=True,cache=False,freeze=10,mosaic=0.,mixup=0.,patience=8,
                project=str(root/'runs'),name='accident_candidate',exist_ok=False)
    model.val(data=str(data),split='test',imgsz=512,batch=1,device=0,
              project=str(root/'runs'),name='candidate_test')
    print('Candidate only; production model unchanged. Unseen-video temporal evaluation still required.')

if __name__=='__main__':main()
