"""Opt-in real upload regression. Outputs isolated; outbound Bolna requests prohibited."""
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.request import urlopen
from urllib.parse import urlparse
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(CCAI_FORCE_SIMULATION='1', CCAI_ENABLE_LIVE_DEMO='0', BOLNA_SIMULATION_MODE='true')
os.environ.pop('CCAI_VALIDATE_REGIONS', None)

import yaml
from streamlit.testing.v1 import AppTest


def main():
    clips_root = Path(sys.argv[1])
    videos = [clips_root / f'video{n}.mp4' for n in (101,102,104,111,124,147)]
    videos += [ROOT/'data/demo/parked-bikes.mp4', ROOT/'data/demo/approach-control.mp4']
    if len(sys.argv) > 2:
        videos = [Path(p) for p in sys.argv[2:]]
    missing = [str(p) for p in videos if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    work = ROOT / 'output/review_validation' / time.strftime('%Y%m%d-%H%M%S')
    (work/'config').mkdir(parents=True)
    shutil.copytree(ROOT/'config', work/'config', dirs_exist_ok=True)
    cfg = yaml.safe_load((ROOT/'config/config.yaml').read_text())
    cfg['detection']['model_path'] = str(ROOT/cfg['detection']['model_path'])
    (work/'config/config.yaml').write_text(yaml.safe_dump(cfg))
    shutil.copytree(ROOT/'assets', work/'assets')
    os.chdir(work)
    results = []
    # Only authentication and external calling are substituted. Actual models,
    # tracking, processing, evidence, reports, and Streamlit upload code execute.
    def local_only(request, *args, **kwargs):
        if urlparse(request.full_url).hostname not in ('127.0.0.1', 'localhost'):
            raise AssertionError('Outbound call forbidden during validation')
        return urlopen(request, *args, **kwargs)

    with patch('src.control_room_access.require_control_room'), patch(
            'src.ambulance_caller.urlopen', side_effect=local_only):
        app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=600).run()
        for clip in videos:
            started = time.perf_counter()
            app.sidebar.get('file_uploader')[0].upload(clip.name, clip.read_bytes()).run(timeout=600)
            failures = [str(e.message) for e in app.exception]
            run = Path(app.session_state['demo_run'])
            alerts = json.loads((run/'alerts.json').read_text()) if (run/'alerts.json').exists() else []
            summary = json.loads((run/'analysis.json').read_text()) if (run/'analysis.json').exists() else {}
            result = dict(video=clip.name, exceptions=failures, errors=[e.value for e in app.error],
                          elapsed=round(time.perf_counter()-started,2), frames=summary.get('frames'),
                          incidents=[dict(severity=a['severity'],type=a['details'].get('accident_type'),
                                          time=a['timestamp_sec'],vehicles=a['details'].get('vehicles_involved'),
                                          call=(a.get('bolna_demo_call') or {}).get('status'),
                                          evidence_exists=Path(a['evidence']).is_file()) for a in alerts])
            # A normal Streamlit rerun must not create another analysis/call.
            before = len(list(Path('output/demo_runs').glob('*')))
            app.run(timeout=600)
            result['rerun_created_analysis'] = len(list(Path('output/demo_runs').glob('*'))) != before
            results.append(result)
            (work/'results.json').write_text(json.dumps(results,indent=2))
            print(json.dumps(result),flush=True)
        for page in ('Command Center','Incident History','Evidence Gallery','Emergency Response','System Information'):
            app.radio[0].set_value(page).run(timeout=600)
            if app.exception:
                raise AssertionError([e.message for e in app.exception])
        print('All navigation pages rendered.',flush=True)
    print(f'Results: {work / "results.json"}',flush=True)
    if any(r['errors'] or r['exceptions'] or r['frames'] is None for r in results):
        raise SystemExit('Validation failed: one or more uploads did not complete.')


if __name__ == '__main__':
    main()
