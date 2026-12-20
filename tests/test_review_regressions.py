import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from src.dashboard_ui import archive_index, gallery_severity, read_json, status_of
from src.runtime_config import configure_detection
from src.response_tracker import register, apply, history, latest_call_status


class ReviewRegressionTests(unittest.TestCase):
    def test_shared_production_settings_and_experimental_gate(self):
        with patch.dict(os.environ, {'CCAI_VALIDATE_REGIONS': '1'}):
            cfg = configure_detection({}, live=True)['collision']
            self.assertFalse(cfg['independent_regions'])
            self.assertTrue(cfg['rollover_pose_recovery'])
            self.assertTrue(cfg['motorcycle_occlusion_recovery'])
            self.assertTrue(configure_detection({}, live=False)['collision']['independent_regions'])

    def test_history_reads_legacy_cli_and_dashboard_and_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for child in ('old-cli', 'demo_runs/new-ui'):
                folder = root / child
                folder.mkdir(parents=True)
                (folder / 'alerts.json').write_text('[]')
            self.assertEqual(len(archive_index(root)), 3)
            path = root / 'old-cli/alerts.json'
            self.assertEqual(read_json(path, None), [])
            path.write_text('[{"severity":"MODERATE"}]')
            self.assertEqual(read_json(path, None)[0]['severity'], 'MODERATE')

    def test_moderate_report_not_hidden_by_filename(self):
        for video in (101, 102, 104, 111, 124, 147):
            self.assertEqual(gallery_severity(Path(f'video{video}_example.jpg'),
                                             {'severity': 'MODERATE'}), 'MODERATE')

    def test_delayed_extraction_same_timestamp_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'responses.db'
            register('incident', 'execution', 'agent', 'simulated', db)
            payload = dict(id='execution', agent_id='agent', status='completed',
                           updated_at='2026-12-19T10:00:00Z')
            self.assertTrue(apply(payload, db))
            payload['extracted_data'] = {'CCAI Response': {'acknowledged': 'yes', 'dispatch_status': 'reported'}}
            self.assertTrue(apply(payload, db))
            self.assertFalse(apply(payload, db))
            self.assertEqual([r['status'] for r in history(db)], ['completed', 'acknowledged', 'dispatch_reported'])
            self.assertEqual(latest_call_status('execution', db), 'completed')
            payload.update(status='ringing', updated_at='2026-12-19T10:01:00Z')
            self.assertFalse(apply(payload, db))

    def test_report_uses_provider_result(self):
        with patch('src.response_tracker.latest_call_status', return_value='completed'):
            self.assertIn('Completed', status_of({'bolna_demo_call': {'status': 'initiated', 'execution_id': 'test'}}))
        self.assertEqual(status_of({}), 'No notification recorded')

    def test_unknown_eta_is_not_an_invented_arrival_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'response.db'
            register('incident','execution','agent','simulated',db)
            payload=dict(id='execution',agent_id='agent',status='completed',updated_at='2026-12-19T10:00:00Z',
                         extracted_data={'CCAI Response':{'acknowledged':'yes','eta_minutes':'unknown'}})
            self.assertTrue(apply(payload,db))
            self.assertNotIn('reported_eta_minutes',json.loads(history(db)[0]['details']))
            payload['extracted_data']=['invalid']
            with self.assertRaises(ValueError):
                apply(payload,db)

    def test_decoder_short_read_is_not_success(self):
        import cv2
        import numpy as np
        from src.pipeline import AccidentDetectionPipeline
        from src.detector import DetectionResult
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.side_effect = lambda key: {cv2.CAP_PROP_FPS:25, cv2.CAP_PROP_FRAME_COUNT:10, 3:32, 4:32}.get(key,0)
            capture.read.side_effect = [(True, np.zeros((32,32,3),dtype=np.uint8)), (False,None)]
            pipeline = AccidentDetectionPipeline({'video': {'save_annotated':False, 'archive_dir':str(root/'archive')}})
            pipeline.detector = Mock()
            pipeline.detector.detect_and_track.return_value = DetectionResult([], [], [], [], [])
            pipeline.detector.separate_vehicles_persons.side_effect = lambda det: (det, det)
            with patch('src.pipeline.cv2.VideoCapture', return_value=capture):
                with self.assertRaisesRegex(ValueError, 'Incomplete video analysis'):
                    pipeline.process_video('input.mp4',str(root/'run'))
            self.assertEqual(json.loads((root/'run/analysis.json').read_text())['status'],'incomplete')


if __name__ == '__main__':
    unittest.main()
