import unittest

from src.voice_agent import CCAITrafficGuardianVoiceAgent, IncidentReport


class TestCCAITrafficGuardianVoiceAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = CCAITrafficGuardianVoiceAgent(
            authorized_recipients=["+15550001111"]
        )
        self.incident = IncidentReport(
            location="Visakhapatnam Highway NH-16, Road No. 14",
            timestamp="2026-12-09T11:30:00Z",
            severity="SERIOUS",
            vehicles_involved=2,
        )

    def test_authorized_demo_call_contains_required_details(self) -> None:
        payload = self.agent.initiate_demo_call("+15550001111", self.incident)
        opening = payload["opening_script"]
        self.assertIn("CCAI Traffic Guardian", opening)
        self.assertIn("Team En Setu", opening)
        self.assertIn("demonstration", opening.lower())
        self.assertIn("not a real emergency", opening.lower())
        self.assertIn(self.incident.location, opening)
        self.assertIn(self.incident.timestamp, opening)
        self.assertIn(self.incident.severity, opening)
        self.assertIn(str(self.incident.vehicles_involved), opening)
        self.assertIn("acknowledge", opening.lower())

    def test_unauthorized_recipient_raises_permission_error(self) -> None:
        with self.assertRaises(PermissionError):
            self.agent.initiate_demo_call("911", self.incident)

    def test_closing_script_thanks_recipient(self) -> None:
        closing = self.agent.build_closing_script()
        self.assertIn("Thank you", closing)
        self.assertIn("Goodbye", closing)


if __name__ == "__main__":
    unittest.main()
