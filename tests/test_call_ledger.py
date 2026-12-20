"""Tests for durable call deduplication with no external phone requests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from src.ambulance_caller import resolve_location, trigger_bolna_demo_call
from src.call_ledger import call_fingerprint, claim_call


class CallLedgerTests(unittest.TestCase):
    def test_simultaneous_claims_grant_only_one_request(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "calls.sqlite3"
            with ThreadPoolExecutor(max_workers=4) as workers:
                attempts = list(workers.map(lambda _: claim_call(db, "clip", "+15550001111"), range(8)))
            self.assertEqual(sum(attempt is not None for attempt in attempts), 1)

    def test_renamed_upload_cannot_redial_after_unknown_delivery(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "original.mp4"
            second = root / "renamed.mp4"
            first.write_bytes(b"same upload")
            second.write_bytes(first.read_bytes())
            settings = {
                "BOLNA_API_KEY": "mock",
                "BOLNA_AGENT_ID": "test-agent",
                "BOLNA_DEMO_RECIPIENT_PHONE": "+15550001111",
                "BOLNA_SIMULATION_MODE": "false",
                "BOLNA_CALL_LEDGER_PATH": str(root / "calls.sqlite3"),
            }
            location = resolve_location({"latitude": 17.6, "longitude": 83.2})
            with patch("src.ambulance_caller.urlopen", side_effect=URLError("timeout")) as post:
                first_result = trigger_bolna_demo_call(
                    {"incident_id": "first-upload", "severity": "SERIOUS"}, location,
                    settings=settings, fingerprint=call_fingerprint(first),
                )
                second_result = trigger_bolna_demo_call(
                    {"incident_id": "second-upload", "severity": "SERIOUS"}, location,
                    settings=settings, fingerprint=call_fingerprint(second),
                )
            self.assertEqual(first_result["status"], "delivery_unknown")
            self.assertEqual(second_result["status"], "skipped_duplicate_clip")
            post.assert_called_once()
