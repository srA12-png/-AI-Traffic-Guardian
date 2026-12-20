import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from src.response_tracker import connect, register, apply, history
from src.response_webhook import BoundedWebhookServer, Receiver, reconcile_recent_calls


class WebhookTests(unittest.TestCase):
    def test_authenticated_verified_update_and_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/'response.db'
            register('incident', 'execution', 'agent', 'simulated', db)
            provider = dict(id='execution',agent_id='agent',updated_at='2026-12-19T10:00:00Z',
                            status='completed',extracted_data={'CCAI Response':{'dispatch_status':'reported'}})
            with patch.dict(os.environ, {'CCAI_WEBHOOK_SECRET':'test-only-secret-'*3}), patch(
                    'src.response_webhook.connect', side_effect=lambda:connect(db)), patch(
                    'src.response_webhook.apply', side_effect=lambda data:apply(data,db)), patch(
                    'src.response_webhook.verified_execution', return_value=provider) as fetch:
                server = BoundedWebhookServer(('127.0.0.1',0),Receiver)
                worker = threading.Thread(target=server.serve_forever,daemon=True)
                worker.start()
                def request(path='/bolna', secret=None, body=None):
                    headers = {} if secret is None else {'X-CCAI-Webhook-Secret':secret}
                    req = Request(f'http://127.0.0.1:{server.server_port}{path}',
                                  data=json.dumps(body or {'id':'execution'}).encode(),headers=headers)
                    try:
                        with urlopen(req,timeout=5) as response:
                            return response.status
                    except HTTPError as error:
                        error.close()
                        return error.code
                try:
                    self.assertEqual(request(),401)
                    self.assertEqual(request('/output/alerts.json'),404)
                    fetch.assert_not_called()
                    self.assertEqual(request(secret='test-only-secret-'*3,body={'id':'unknown'}),409)
                    self.assertEqual(request(secret='test-only-secret-'*3),200)
                    self.assertEqual(request(secret='test-only-secret-'*3),200)
                    self.assertEqual([r['status'] for r in history(db)],['completed','dispatch_reported'])
                    provider['agent_id']='wrong-agent'
                    self.assertEqual(request(secret='test-only-secret-'*3),400)
                finally:
                    server.shutdown()
                    server.server_close()
                    worker.join()

    def test_reconciliation_disabled_in_simulation(self):
        with patch.dict(os.environ, {'CCAI_FORCE_SIMULATION':'1'}):
            from unittest.mock import Mock
            fetch = Mock()
            reconcile_recent_calls(fetch)
            fetch.assert_not_called()

    def test_reconciliation_recovers_missed_webhook(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/'response.db'
            register('incident','execution','agent','simulated',db)
            payload=dict(id='execution',agent_id='agent',updated_at='2026-12-19T10:00:00Z',status='no-answer')
            with patch.dict(os.environ, {'CCAI_FORCE_SIMULATION':'0'}), patch('src.response_tracker.DB',db), patch(
                    'src.response_webhook.connect',side_effect=lambda:connect(db)), patch(
                    'src.response_webhook.apply',side_effect=lambda p:apply(p,db)):
                reconcile_recent_calls(lambda execution:payload)
            self.assertEqual(history(db)[0]['status'],'no-answer')
