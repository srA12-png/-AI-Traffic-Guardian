"""Isolated binary scene research; never dispatches or changes production models."""
import argparse
import csv
import json
import os
import random
from pathlib import Path

ROOT = Path('D:/CCAI_Training')
for key, folder in {'TORCH_HOME':'torch_cache', 'MPLCONFIGDIR':'matplotlib_cache',
                    'TEMP':'temp', 'TMP':'temp'}.items():
    os.environ[key] = str(ROOT / folder)
os.environ['CCAI_FORCE_SIMULATION'] = '1'

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def metrics(labels, scores, threshold):
    y, p = np.asarray(labels), np.asarray(scores) >= threshold
    tp, tn = int(((y == 1) & p).sum()), int(((y == 0) & ~p).sum())
    fp, fn = int(((y == 0) & p).sum()), int(((y == 1) & ~p).sum())
    precision, recall = tp / max(tp+fp, 1), tp / max(tp+fn, 1)
    return dict(accuracy=(tp+tn)/max(len(y), 1), precision=precision, recall=recall,
                f1=2*precision*recall/max(precision+recall, 1e-12),
                false_positive_rate=fp/max(fp+tn, 1), false_negative_rate=fn/max(fn+tp, 1),
                confusion_matrix=[[tn, fp], [fn, tp]], threshold=float(threshold))


class Scenes(Dataset):
    def __init__(self, rows, training=False):
        self.rows = rows
        operations = [transforms.Resize((224, 224))]
        if training:
            operations += [transforms.ColorJitter(brightness=.2, contrast=.2),
                           transforms.RandomApply([transforms.GaussianBlur(3)], p=.15)]
        self.transform = transforms.Compose(operations + [transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406], [.229,.224,.225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row['image']) as image:
            return self.transform(image.convert('RGB')), row['target']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--output', default=str(ROOT/'runs/scene_resnet18_v1'))
    parser.add_argument('--manifest', help='Prepared scene-label manifest; overrides object-derived research labels')
    parser.add_argument('--initial-checkpoint', type=Path)
    args = parser.parse_args()
    output = Path(args.output)
    if output.drive.upper() != 'D:':
        raise ValueError('Outputs must be on D:')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'best.pt').exists():
        raise RuntimeError('Use a new output directory; existing checkpoints are preserved')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    manifest = json.loads((ROOT/'prepared/cctv/manifest.json').read_text())
    split_map = json.loads((ROOT/'training/cctv_research_v1/split_manifest.json').read_text())['splits']
    rows = []
    for row in manifest:
        if row['id'] not in split_map:
            continue
        # Existing source accident boxes establish scene presence. A non-accident
        # object does not prove a whole scene is normal: exclude mixed scenes from negatives.
        classes = {box[0] for box in row['annotations']}
        if not classes or not classes <= {0, 1}:
            continue
        rows.append(dict(id=row['id'], image=row['image'], target=int(0 in classes),
                         split=split_map[row['id']]))
    if args.manifest:
        rows = json.loads(Path(args.manifest).read_text())
        membership = {}
        for row in rows:
            if row['target'] not in (0, 1) or row['split'] not in ('train', 'val', 'test'):
                raise ValueError('Invalid target or split')
            group = row['group']
            if group in membership and membership[group] != row['split']:
                raise ValueError('Original recording crosses splits')
            membership[group] = row['split']
    (output/'manifest.json').write_text(json.dumps(rows, indent=2))
    stats = {s:{str(c):sum(r['split']==s and r['target']==c for r in rows)
                for c in (0,1)} for s in ('train','val','test')}
    if any(stats[s][str(c)] < 10 for s in stats for c in (0,1)):
        raise ValueError(f'Insufficient class coverage; training blocked: {stats}')
    (output/'dataset_statistics.json').write_text(json.dumps(dict(counts=stats,
        camera_independent=False, classes=['NORMAL_TRAFFIC','ACCIDENT'],
        source_manifest=args.manifest,
        limitations=['Camera identities unavailable; original recording and perceptual groups used when provided.',
                     'Source annotations not exhaustively visually verified.',
                     'Clip-derived image labels are weak labels without frame-level boundaries.' if args.manifest else 'Non-accident boxes are weak scene-negative labels.',
                     'No verified accident subtype labels.']), indent=2))
    loaders = {s:DataLoader(Scenes([r for r in rows if r['split']==s], s=='train'),
               batch_size=8, shuffle=s=='train', num_workers=0, pin_memory=True)
               for s in ('train','val','test')}
    model = models.resnet18(weights=None if args.initial_checkpoint else models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(nn.Dropout(.3), nn.Linear(model.fc.in_features, 2))
    learning_rate = 1e-4
    if args.initial_checkpoint:
        model.load_state_dict(torch.load(args.initial_checkpoint, map_location='cpu',
                                         weights_only=True)['state_dict'])
        model.requires_grad_(False)
        model.layer4.requires_grad_(True)
        model.fc.requires_grad_(True)
        learning_rate = 2e-5
    model.cuda()
    with torch.inference_mode():
        assert model(torch.zeros(1,3,224,224,device='cuda')).shape == (1,2)
    counts = np.array([stats['train'][str(c)] for c in (0,1)])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum()/(2*counts),
                                                        dtype=torch.float32, device='cuda'))
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    scaler = torch.amp.GradScaler('cuda')

    def evaluate(loader):
        model.eval(); labels=[]; scores=[]; total=0
        with torch.inference_mode():
            for x,y in loader:
                x,y=x.cuda(),y.cuda()
                with torch.autocast('cuda'):
                    logits=model(x); loss=criterion(logits,y)
                total += loss.item()*len(y)
                labels.extend(y.cpu().tolist()); scores.extend(logits.float().softmax(1)[:,1].cpu().tolist())
        return total/len(labels), labels, scores

    history=[]; best=float('inf'); stale=0
    for epoch in range(args.epochs):
        model.train(); total=0
        if args.initial_checkpoint:
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        for x,y in loaders['train']:
            x,y=x.cuda(),y.cuda(); optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss=criterion(model(x),y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            total+=loss.item()*len(y)
        val_loss,y,p=evaluate(loaders['val']); scheduler.step(val_loss)
        record=dict(epoch=epoch+1, train_loss=total/len(loaders['train'].dataset),
                    val_loss=val_loss, **metrics(y,p,.5))
        history.append(record); print(json.dumps(record),flush=True)
        (output/'history.json').write_text(json.dumps(history,indent=2))
        checkpoint=dict(state_dict=model.state_dict(), epoch=epoch+1,
                        architecture='resnet18', classes=['NORMAL_TRAFFIC','ACCIDENT'])
        torch.save(checkpoint,output/'last.pt')
        if val_loss < best:
            best=val_loss; stale=0; torch.save(checkpoint,output/'best.pt')
        else:
            stale+=1
        if stale>=8:
            break
    model.load_state_dict(torch.load(output/'best.pt',weights_only=True)['state_dict'])
    _,y,p=evaluate(loaders['val'])
    candidates=[metrics(y,p,t) for t in np.linspace(.05,.95,91)]
    if args.initial_checkpoint:
        selected=max(candidates,key=lambda m:((m['recall'] + 1-m['false_positive_rate'])/2,
                                               m['f1']))
    else:
        selected=max(candidates,key=lambda m:(m['f1'],-m['false_positive_rate']))
    (output/'validation_thresholds.json').write_text(json.dumps(candidates,indent=2))
    _,ty,tp=evaluate(loaders['test'])
    report=dict(validation=selected,test=metrics(ty,tp,selected['threshold']),
                normal_class=metrics(1-np.array(ty),1-np.array(tp),1-selected['threshold']),
                checkpoint=str(output/'best.pt'), device=torch.cuda.get_device_name(),
                production_integrated=False)
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    with (output/'test_predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['label','accident_probability']); writer.writerows(zip(ty,tp))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.plot([r['train_loss'] for r in history],label='Training')
    plt.plot([r['val_loss'] for r in history],label='Validation')
    plt.xlabel('Epoch (zero indexed)'); plt.ylabel('Loss'); plt.legend()
    plt.savefig(output/'loss_curves.png'); plt.close()
    plt.imshow(report['test']['confusion_matrix']); plt.xticks([0,1],['Normal','Accident'])
    plt.yticks([0,1],['Normal','Accident']); plt.xlabel('Predicted'); plt.ylabel('Source label')
    for i in range(2):
        for j in range(2):
            plt.text(j,i,str(report['test']['confusion_matrix'][i][j]),ha='center')
    plt.savefig(output/'confusion_matrix.png'); plt.close()
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
