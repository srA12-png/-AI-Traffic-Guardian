import json
import os
import unittest
from unittest.mock import patch

from src.ambulance_caller import (
    dispatch_ambulance_async,
    reset_dispatched_incidents,
    resolve_location,
    trigger_bolna_demo_call,
)


class ResolveLocationTests(unittest.TestCase):
    def test_missing_coordinates_are_reported_as_unavailable(self):
        location = resolve_location({"label": "Camera 14", "source": "camera_config"})

        self.assertEqual(location["status"], "unavailable")
        self.assertIsNone(location["latitude"])
        self.assertEqual(location["label"], "Camera 14")

    def test_valid_coordinates_are_normalized(self):
        location = resolve_location({
            "latitude": "17.6868",
            "longitude": 83.2185,
            "source": "gps",
        })

        self.assertEqual(location["status"], "identified")
        self.assertEqual(location["latitude"], 17.6868)
        self.assertEqual(location["source"], "gps")

    def test_invalid_or_partial_coordinates_are_rejected(self):
        for value in (
            {"latitude": 10},
            {"latitude": 91, "longitude": 0},
            {"latitude": "not-a-number", "longitude": 0},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_location(value)


class EmergencyDispatchTests(unittest.TestCase):
    def test_demo_mode_is_explicitly_simulated(self):
        response, thread = dispatch_ambulance_async(
            {"severity": "SERIOUS"},
            resolve_location(None),
            webhook_url="",
        )

        self.assertEqual(response["status"], "simulated")
        self.assertIsNone(thread)

    def test_webhook_requires_an_identified_location(self):
        response, thread = dispatch_ambulance_async(
            {"severity": "SERIOUS"},
            resolve_location(None),
            webhook_url="https://dispatch.example/alerts",
        )

        self.assertEqual(response["status"], "blocked_missing_location")
        self.assertIsNone(thread)

    def test_webhook_requires_https(self):
        response, thread = dispatch_ambulance_async(
            {"severity": "SERIOUS"},
            resolve_location({"latitude": 17.6, "longitude": 83.2}),
            webhook_url="http://dispatch.example/alerts",
        )

        self.assertEqual(response["status"], "failed")
        self.assertIsNone(thread)

    def test_webhook_sends_incident_and_location(self):
        class FakeResponse:
            status = 202

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        location = resolve_location({"latitude": 17.6, "longitude": 83.2})
        incident = {"severity": "SERIOUS", "frame_idx": 42}
        with patch("src.ambulance_caller.urlopen", return_value=FakeResponse()) as urlopen:
            response, thread = dispatch_ambulance_async(
                incident,
                location,
                webhook_url="https://dispatch.example/alerts",
            )
            self.assertIsNotNone(thread)
            thread.join(timeout=2)

        self.assertEqual(response["status"], "sent")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["incident"], incident)
        self.assertEqual(payload["location"]["latitude"], 17.6)


class BolnaDemoCallTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"BOLNA_SIMULATION_MODE": "true", "BOLNA_DEMO_RECIPIENT_PHONE": ""})
        env.start()
        self.addCleanup(env.stop)
        reset_dispatched_incidents()
        self.location = resolve_location({
            "latitude": 17.6868,
            "longitude": 83.2185,
            "label": "Visakhapatnam Highway NH-16, Road No. 14",
        })
        self.incident = {
            "incident_id": "inc-001",
            "severity": "SERIOUS",
            "timestamp": "2026-12-09T11:30:00Z",
            "vehicles_involved": 2,
        }

    def test_simulation_mode_enabled_by_default(self):
        result = trigger_bolna_demo_call(self.incident, self.location)
        self.assertEqual(result["status"], "simulated")
        self.assertEqual(result["user_data"]["vehicles_involved"], 2)

    def test_non_serious_accident_is_skipped(self):
        result = trigger_bolna_demo_call({"severity": "MINOR"}, self.location)
        self.assertEqual(result["status"], "skipped_non_serious")

    def test_duplicate_serious_accident_is_prevented(self):
        first = trigger_bolna_demo_call(self.incident, self.location)
        second = trigger_bolna_demo_call(self.incident, self.location)
        self.assertEqual(first["status"], "simulated")
        self.assertEqual(second["status"], "skipped_duplicate")

    def test_emergency_number_is_blocked(self):
        with patch.dict(os.environ, {"BOLNA_DEMO_RECIPIENT_PHONE": "911"}):
            result = trigger_bolna_demo_call(self.incident, self.location)
        self.assertEqual(result["status"], "blocked_emergency_number")

    def test_mocked_bolna_api_call_sends_dynamic_incident_data(self):
        class FakeBolnaResponse:
            status = 200

            def read(self):
                return json.dumps({"execution_id": "exec-123"}).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        env = {
            "BOLNA_API_KEY": "test-key",
            "BOLNA_AGENT_ID": "agent-123",
            "BOLNA_DEMO_RECIPIENT_PHONE": "+15550001111",
            "BOLNA_SIMULATION_MODE": "false",
        }
        with patch.dict(os.environ, env), patch(
            "src.ambulance_caller.urlopen", return_value=FakeBolnaResponse()
        ) as mock_urlopen:
            result = trigger_bolna_demo_call(self.incident, self.location)

        self.assertEqual(result["status"], "initiated")
        self.assertEqual(result["execution_id"], "exec-123")
        req = mock_urlopen.call_args.args[0]
        sent = json.loads(req.data.decode("utf-8"))
        self.assertEqual(sent["agent_id"], "agent-123")
        self.assertEqual(sent["recipient_phone_number"], "+15550001111")
        self.assertEqual(sent["user_data"]["severity"], "SERIOUS")
        self.assertEqual(sent["user_data"]["vehicles_involved"], 2)

    def test_failed_call_does_not_block_subsequent_valid_attempt(self):
        env_missing = {"BOLNA_SIMULATION_MODE": "false"}
        with patch.dict(os.environ, env_missing, clear=True):
            failed = trigger_bolna_demo_call(self.incident, self.location)
        self.assertEqual(failed["status"], "failed_missing_config")

        retry = trigger_bolna_demo_call(self.incident, self.location, simulation_mode=True)
        self.assertEqual(retry["status"], "simulated")

    def test_missing_location_and_vehicle_count_are_not_fabricated(self):
        incident = {"incident_id": "inc-002", "severity": "SERIOUS"}
        result = trigger_bolna_demo_call(incident, resolve_location(None))
        self.assertEqual(result["status"], "simulated")
        self.assertIsNone(result["user_data"]["location"])
        self.assertIsNone(result["user_data"]["vehicles_involved"])


if __name__ == "__main__":
    unittest.main()
