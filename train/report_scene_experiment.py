"""Create charts and an honest research report from saved results; no training."""
import csv
import json
import os
import sys
from pathlib import Path
os.environ['MPLCONFIGDIR']='D:/CCAI_Training/matplotlib_cache'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_scene_cnn import metrics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

ROOT=Path('D:/CCAI_Training')

def main():
    image_run=ROOT/'runs/scene_resnet18_dcsass_v1'
    temporal_run=ROOT/'runs/temporal_resnet18_dcsass_v1'
    prep=json.loads((ROOT/'prepared/scene_cnn_v1/preparation_report.json').read_text())
    scores=list(csv.DictReader((image_run/'test_predictions.csv').open()))
    fixed=metrics([int(r['label']) for r in scores],[float(r['accident_probability']) for r in scores],.5)
    (image_run/'fixed_threshold_test_metrics.json').write_text(json.dumps(fixed,indent=2))
    for run in (image_run,temporal_run):
        history=json.loads((run/'history.json').read_text())
        result=json.loads((run/'metrics.json').read_text())
        plt.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Training')
        plt.plot([r['epoch'] for r in history],[r['val_loss'] for r in history],label='Validation')
        plt.xlabel('Epoch');plt.ylabel('Loss');plt.legend();plt.savefig(run/'loss_curves.png');plt.close()
        matrix=result['test']['confusion_matrix']
        plt.imshow(matrix);plt.xticks([0,1],['Normal','Accident']);plt.yticks([0,1],['Normal','Accident'])
        plt.xlabel('Prediction');plt.ylabel('Source label')
        for i in range(2):
            for j in range(2):plt.text(j,i,str(matrix[i][j]),ha='center')
        plt.savefig(run/'confusion_matrix.png');plt.close()
    image_metrics=json.loads((image_run/'metrics.json').read_text())
    temporal_metrics=json.loads((temporal_run/'metrics.json').read_text())
    text=['# CCAI CNN research experiment — 11 December 2026','',
        'Outcome: training completed; integration rejected because false positives are excessive. No production models or dashboard behavior changed. All pipeline evaluation calls were simulated.', '',
        '## Data and permissions', '',
        'DCSASS, Mateo Hervas and collaborators, CC BY-NC-SA 4.0, research/non-commercial use. Based on the UCF-Crime work credited by the source. Preserve attribution and share-alike obligations when distributing adapted material. Source: https://www.kaggle.com/datasets/mateohervas/dcsass-dataset',
        'The ckay16 source declares “Database: Open Database, Contents: © Original Authors”; content-training rights were not established, so it was excluded. Additional synthetic/competition datasets were not needed for this pilot.',
        'The previous CC0 object-detection dataset remains intact. Its full-scene conversion had only 33 normal-only images and zero test negatives; that preliminary run was stopped before a completed epoch. Vehicle boxes are not reliable negative scene labels, so those images were excluded from this scene-classification experiment.',
        f'Downloaded {prep["downloaded_clips"]} road-only short clips from {prep["source_videos"]} original recording IDs. CRC and decompressed size were checked. Exact duplicate frames removed; perceptual Hamming distance <=6 joins original-recording groups. There are {prep["groups"]} final groups.',
        f'Image counts by source labels: {json.dumps(prep["counts"])}. Total 837 images. Temporal clips: 195 train, 42 validation, 42 test.',
        'All frames and clips from each recording stay in one split. Five visually identified problematic recordings were quarantined (aftermath mislabeled normal, or unrelated indoor scenes). Two malformed annotation references were excluded, not silently corrected.',
        'Camera IDs unavailable: this is NOT camera-independent validation. Only a sample of labels was visually inspected. Clip labels are weak frame labels and some remaining errors are possible. Clips were selected by deterministic digest (two per class per recording), not by predictions.', '',
        '## Training', '',
        'ResNet18 ImageNet transfer, 224x224, dropout 0.3, two-class linear head; full backbone fine-tuning. Batch 8, AdamW 0.0001, class weights, CUDA mixed precision, seed 42, ReduceLROnPlateau, maximum 50 epochs and patience 8. Best checkpoint selected by validation loss. Training stopped after 10 epochs.',
        'Temporal model: frozen trained ResNet18 features, Conv1d 512→128→64, ReLU/dropout, global average pooling and binary head. Sixteen frames at 16 Hz; batch 4, AdamW 0.0001, mixed precision, patience 8. Stopped after 9 epochs. This pilot has no rollover/subtype or event-boundary supervision.',
        'GPU verified with real CUDA tensor execution and ResNet18 forward inference: NVIDIA RTX 3050 Laptop GPU; torch 2.13.0+cu126, torchvision 0.28.0+cu126.', '',
        '## Held-out classification results', '',
        '| Model | Accuracy | Accident precision | Recall | F1 | False-positive rate | False-negative rate |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,result in [('Image CNN',image_metrics),('Temporal CNN',temporal_metrics)]:
        m=result['test'];text.append('| '+name+' | '+' | '.join(f'{100*m[k]:.2f}%' for k in ('accuracy','precision','recall','f1','false_positive_rate','false_negative_rate'))+' |')
    text += ['',f'Image confusion matrix [[TN, FP], [FN, TP]]: {image_metrics["test"]["confusion_matrix"]}. Temporal: {temporal_metrics["test"]["confusion_matrix"]}.',
        f'Validation-selected maximum-F1 thresholds: image {image_metrics["validation"]["threshold"]:.2f}, temporal {temporal_metrics["validation"]["threshold"]:.2f}. They are research operating points, not approved alert thresholds. No test labels were used for selection.',
        f'Image CNN at fixed 0.50 threshold: {json.dumps(fixed)}.',
        f'Normal-class image performance: {json.dumps(image_metrics["normal_class"])}.', '',
        '## Video comparison', '']
    comparison_path=ROOT/'runs/scene_video_validation_v1/comparison.json'
    if comparison_path.exists():
        comparison=json.loads(comparison_path.read_text())
        from PIL import Image, ImageDraw
        video_root=comparison_path.parent
        results=json.loads((video_root/'results.json').read_text())
        selected=[r for r in results if Path(r['path']).name in
                  ('video104.mp4','video124.mp4','RoadAccidents003_x264_0.mp4','parked-bikes.mp4')]
        canvas=Image.new('RGB',(720,300*len(selected)),'white');draw=ImageDraw.Draw(canvas)
        for n,row in enumerate(selected):
            folder=next(p for p in video_root.iterdir() if p.is_dir() and p.name.endswith(Path(row['path']).stem))
            source=folder/'scene_candidate.jpg'
            if source.exists():
                picture=Image.open(source).convert('RGB');picture.thumbnail((720,250))
                canvas.paste(picture,(0,n*300+45))
            draw.text((8,n*300+5),Path(row['path']).name+' | source label: '+str(row['target']),fill='black')
            draw.text((8,n*300+23),'CNN candidate: '+str(row['cnn_candidate'])+'; NOT a localized or confirmed accident',fill='black')
        canvas.save(video_root/'candidate_examples.jpg')
        text += ['Same videos processed by independent CNN, standalone accident-region YOLO and the current CLI baseline without the dashboard-only rollover fallback. CNN/YOLO candidate metrics are clip-presence metrics, not localized event accuracy.',
                 '```json',json.dumps(comparison,indent=2),'```']
        from tools.evaluate_accidents import CASES, metrics as event_metrics
        annotations={name:(intervals,count,kind) for name,intervals,count,kind in CASES}
        archived=Path('output/upgrade_validation/baseline_results.json')
        if archived.exists():
            cases=[]
            for row in json.loads(archived.read_text()):
                if row['video'] in annotations:
                    intervals,count,kind=annotations[row['video']]
                elif row['video']=='parked-bikes.mp4':
                    intervals,count,kind=[],0,'negative'
                else:continue
                cases.append(dict(**row,intervals=intervals,vehicle_count=count,kind=kind))
            original=event_metrics(cases)
            (ROOT/'runs/scene_video_validation_v1/archived_original_event_metrics.json').write_text(json.dumps(original,indent=2))
            text += ['', 'Archived original baseline on the same development filenames (historical saved output, not a fresh rerun):',
                     '```json',json.dumps(original,indent=2),'```',
                     'No after-integration event metric is reported: the CNN was rejected before integration. Its scene candidates have no validated location/participant assignment.']
    else:
        text += ['Video comparison is still running; no final video result claimed.']
    text += ['', '## Limitations and integration decision', '',
        'Both models fit training samples but generalize poorly. High recall is achieved by flagging most normal clips. They have not demonstrated useful improvement and are NOT enabled in production. A scene candidate cannot establish accident location, vehicle count or severity.',
        'Dedicated rollover, motorcycle-fall, near-miss, braking, parked-vehicle and crowd labels are absent. No subtype recognition accuracy is claimed. Short one-second clips omit the motion context required by the existing pipeline. Existing demo clips are reused development tests, not unfamiliar evidence. Cross-dataset overlap with old YOLO training is unknown.',
        'The historical 100% precision / 60% recall development result uses event matching; it cannot be directly compared to these image or short-clip metrics. No localization mAP or event-time accuracy is claimed without spatial/temporal ground truth.',
        'Next useful dataset work: review longer accident and normal intervals, retain explicit aftermath labels, include harder negative driving footage, and establish subtype/participant annotations. More epochs on this small weak-label subset are not justified.', '',
        '## Artifacts and commands', '',
        'Best image checkpoint: '+str(image_run/'best.pt'),
        'Best temporal checkpoint: '+str(temporal_run/'best.pt'),
        'Each run contains history.json, metrics.json, loss_curves.png and confusion_matrix.png. Image run also includes predictions and validation threshold sweep; temporal run includes frozen features. Video folder contains per-frame raw region boxes/confidences, scene scores, candidate screenshots and baseline evidence.',
        'Source files added: train/acquire_dcsass.py, train/prepare_scene_data.py, train/train_scene_cnn.py, train/train_temporal_cnn.py, train/report_scene_experiment.py, src/scene_cnn.py, tools/evaluate_scene_cnn.py.',
        'Existing tests: 44 run, 43 passed, one optional skipped. Split audit: 837 unique image paths, no original recording ID crossing splits.', '',
        '```powershell',
        "Set-Location 'C:\\Users\\SIVA REDDY\\ccai-app'",
        '$py = "$env:USERPROFILE\\Desktop\\CCAI_V2\\.venv_gpu\\Scripts\\python.exe"',
        "$env:CCAI_FORCE_SIMULATION = '1'",
        '& $py train\\acquire_dcsass.py',
        '& $py train\\prepare_scene_data.py',
        '# To reproduce training, choose a NEW run directory; do not overwrite the completed experiment.',
        '& $py train\\train_scene_cnn.py --manifest D:\\CCAI_Training\\prepared\\scene_cnn_v1\\manifest.json --output D:\\CCAI_Training\\runs\\scene_resnet18_reproduction',
        '# Evaluation uses the completed v1 checkpoints:',
        '& $py tools\\evaluate_scene_cnn.py',
        '& $py train\\report_scene_experiment.py','```']
    (ROOT/'runs/CNN_RESEARCH_REPORT.md').write_text('\n'.join(text),encoding='utf-8')
    print(ROOT/'runs/CNN_RESEARCH_REPORT.md')

if __name__=='__main__':main()
