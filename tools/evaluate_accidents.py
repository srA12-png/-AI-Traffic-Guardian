"""Evaluate local labeled clips without live calls or a large dataset download."""
import argparse
import json
from pathlib import Path
import sys
import time
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import AccidentDetectionPipeline

# Evaluation labels only. The application never reads these labels or filenames.
CASES = [
    ('video101.mp4', [(1.,5.2)], 1, 'rollover'),
    ('video102.mp4', [(3.5,4.5)], 2, 'collision'),
    ('video104.mp4', [(4.5,6.5)], 1, 'rollover'),
    ('video124.mp4', [(3.,4.3)], 2, 'collision'),
    ('video147.mp4', [(2.,5.)], 2, 'collision_with_rollover'),
]


def metrics(cases):
    tp=fp=fn=duplicates=0
    counts_correct=counts_evaluated=rollovers_correct=rollovers_total=0
    for row in cases:
        unmatched=list(row['intervals']); matched=[]
        for alert in row['alerts']:
            match=next((interval for interval in unmatched if interval[0]<=alert['timestamp_sec']<=interval[1]),None)
            if match is not None:
                unmatched.remove(match);matched.append(match);tp+=1
                if row['vehicle_count'] is not None:
                    counts_evaluated+=1
                    counts_correct+=alert['details'].get('vehicles_involved')==row['vehicle_count']
                if 'rollover' in row['kind']:
                    rollovers_correct+=alert['details'].get('accident_type')=='rollover'
            else:
                fp+=1
                duplicates+=any(lo<=alert['timestamp_sec']<=hi for lo,hi in matched)
        fn+=len(unmatched)
        rollovers_total+=len(row['intervals']) if 'rollover' in row['kind'] else 0
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    return dict(true_positives=tp,false_positives=fp,false_negatives=fn,precision=precision,recall=recall,
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.,duplicate_alerts=duplicates,
        vehicle_counts_correct=counts_correct,vehicle_counts_evaluated=counts_evaluated,
        rollovers_recognized=rollovers_correct,rollovers_labeled=rollovers_total,
        localization_accuracy=None,localization_note='No independently labeled bounding-box ground truth; inspect saved participant boxes.',
        generalization_note='Small previously used development set; not an unseen generalization benchmark.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video-dir',required=True)
    parser.add_argument('--output',default='output/upgrade_validation/final')
    args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    cases=[(Path(args.video_dir)/name,intervals,count,kind) for name,intervals,count,kind in CASES]
    cases.append((Path('data/demo/parked-bikes.mp4'),[],0,'negative'))
    for clip,intervals,count,kind in cases:
        if not clip.is_file():
            print('MISSING',clip,flush=True);continue
        cfg=yaml.safe_load(Path('config/config.yaml').read_text())
        folder=output/clip.stem
        cfg['video'].update(save_annotated=False,archive_dir=str(folder/'evidence'))
        cfg['emergency'].update(bolna={'BOLNA_SIMULATION_MODE':'true'},webhook_url=None)
        started=time.perf_counter()
        alerts=AccidentDetectionPipeline(cfg).process_video(str(clip),str(folder))
        rows.append(dict(video=clip.name,intervals=intervals,vehicle_count=count,kind=kind,
                         processing_seconds=time.perf_counter()-started,alerts=alerts))
        (output/'results.json').write_text(json.dumps(dict(cases=rows,metrics=metrics(rows)),indent=2))
        print(clip.name,[(a['timestamp_sec'],a['severity'],a['details']['vehicles_involved']) for a in alerts],flush=True)
    print(json.dumps(metrics(rows),indent=2))

if __name__=='__main__':main()
