"""Experimental temporal convolution over frozen transferred ResNet18 features."""
import json
import os
from pathlib import Path
os.environ['CCAI_FORCE_SIMULATION']='1'
os.environ['TORCH_HOME']='D:/CCAI_Training/torch_cache'
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from train_scene_cnn import metrics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.scene_cnn import SceneCNN
from PIL import Image

ROOT=Path('D:/CCAI_Training')
RUN=ROOT/'runs/scene_resnet18_dcsass_v1'
OUT=ROOT/'runs/temporal_resnet18_dcsass_v1'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'best.pt').exists(): raise RuntimeError('Preserve existing checkpoint')
    torch.manual_seed(42); np.random.seed(42)
    scene=SceneCNN(RUN/'best.pt',.5)
    scene.model.fc=nn.Identity()
    rows=json.loads((ROOT/'prepared/scene_cnn_v1/videos.json').read_text())
    samples=[]; excluded=[]
    for row in rows:
        if row['split'] not in ('train','val','test'): continue
        cap=cv2.VideoCapture(row['path']); fps=cap.get(cv2.CAP_PROP_FPS)
        frames=[]
        while True:
            ok,frame=cap.read()
            if not ok: break
            frames.append(frame)
        cap.release()
        # 16 frames at 16 Hz covers the supplied one-second clips without padding.
        indices=np.rint(np.arange(16)*fps/16).astype(int)
        if fps<=0 or len(frames)<=indices[-1]:
            excluded.append(row['path']);continue
        features=[]
        with torch.inference_mode():
            for start in range(0,16,4):
                batch=torch.stack([scene.transform(Image.fromarray(cv2.cvtColor(frames[i],cv2.COLOR_BGR2RGB)))
                                   for i in indices[start:start+4]]).cuda()
                features.append(scene.model(batch).cpu())
        samples.append(dict(row=row,features=torch.cat(features)))
    torch.save(samples,OUT/'frozen_features.pt')
    loaders={}
    for split in ('train','val','test'):
        subset=[s for s in samples if s['row']['split']==split]
        x=torch.stack([s['features'].T for s in subset]); y=torch.tensor([s['row']['target'] for s in subset])
        if min(torch.bincount(y,minlength=2))<5: raise RuntimeError('Insufficient temporal class coverage')
        loaders[split]=DataLoader(TensorDataset(x,y),batch_size=4,shuffle=split=='train')
    model=nn.Sequential(nn.Conv1d(512,128,3,padding=1),nn.ReLU(),nn.Dropout(.3),
        nn.Conv1d(128,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(64,2)).cuda()
    counts=torch.bincount(loaders['train'].dataset.tensors[1],minlength=2).float().cuda()
    loss_fn=nn.CrossEntropyLoss(weight=counts.sum()/(2*counts))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3)
    scaler=torch.amp.GradScaler('cuda')
    def evaluate(split):
        model.eval(); ys=[]; ps=[]; loss=0
        with torch.inference_mode():
            for x,y in loaders[split]:
                x,y=x.cuda(),y.cuda(); logits=model(x)
                loss+=float(loss_fn(logits,y))*len(y)
                ys.extend(y.cpu().tolist()); ps.extend(logits.softmax(1)[:,1].cpu().tolist())
        return loss/len(ys),ys,ps
    best=float('inf'); stale=0; history=[]
    for epoch in range(50):
        model.train(); total=0
        for x,y in loaders['train']:
            x,y=x.cuda(),y.cuda();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'): loss=loss_fn(model(x),y)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=float(loss.detach())*len(y)
        val,y,p=evaluate('val');schedule.step(val)
        record=dict(epoch=epoch+1,train_loss=total/len(loaders['train'].dataset),val_loss=val,**metrics(y,p,.5))
        history.append(record);print(json.dumps(record),flush=True)
        (OUT/'history.json').write_text(json.dumps(history,indent=2))
        state=dict(state_dict=model.state_dict(),encoder=str(RUN/'best.pt'),sample_hz=16,frames=16)
        torch.save(state,OUT/'last.pt')
        if val<best:
            best=val;stale=0;torch.save(state,OUT/'best.pt')
        else: stale+=1
        if stale>=8:break
    model.load_state_dict(torch.load(OUT/'best.pt',weights_only=True)['state_dict'])
    _,y,p=evaluate('val')
    selected=max([metrics(y,p,t) for t in np.linspace(.05,.95,91)],key=lambda m:(m['f1'],-m['false_positive_rate']))
    _,y,p=evaluate('test')
    report=dict(validation=selected,test=metrics(y,p,selected['threshold']),
        counts={s:len(l.dataset) for s,l in loaders.items()},excluded_short_clips=excluded,
        limitations=['Source clip labels only; no subtype or impact boundary supervision.',
        'Original recording and perceptual grouping; camera identities unavailable.',
        'Research temporal classifier only; not an autonomous localized event detector.'])
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
