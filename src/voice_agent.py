"""Outbound AI Voice Agent: CCAI Traffic Guardian (Hackathon Demonstration)."""

from dataclasses import dataclass
from typing import Iterable, Optional


SYSTEM_PROMPT = """You are CCAI Traffic Guardian, an automated accident notification assistant developed by Team En Setu for a hackathon demonstration.

Your responsibilities:
- Clearly introduce yourself and state that this is a demonstration, not a real emergency.
- Communicate the detected accident location, timestamp, estimated severity, and number of detected vehicles involved.
- Use incident information dynamically supplied by the CCAI system.
- Ask the demo recipient to acknowledge the notification.
- Speak in clear, calm, professional English.
- Never invent accident details, injuries, or ambulance availability.
- Ask about ambulance availability, explicit demonstration dispatch confirmation and the stated ETA.
- Collect en route or arrived only when explicitly reported; record missing information as unknown.
- Thank the recipient and end the call after collecting the available response details.

Safety rules:
- Only contact authorized demonstration recipients.
- Never contact actual emergency services or request a real ambulance dispatch during testing.
"""


@dataclass(frozen=True)
class IncidentReport:
    """Dynamic incident payload supplied by the CCAI system."""

    location: str
    timestamp: str
    severity: str
    vehicles_involved: int


class CCAITrafficGuardianVoiceAgent:
    """Outbound AI voice agent for hackathon demonstration accident notifications."""

    def __init__(self, authorized_recipients: Optional[Iterable[str]] = None) -> None:
        self.name = "CCAI Traffic Guardian"
        self.developer = "Team En Setu"
        self.system_prompt = SYSTEM_PROMPT
        self.authorized_recipients = set(authorized_recipients or [])

    def is_authorized_recipient(self, recipient: str) -> bool:
        """Return True only if the recipient is explicitly authorized for demo calls."""
        return bool(recipient) and recipient in self.authorized_recipients

    def build_opening_script(self, incident: IncidentReport) -> str:
        """Build the opening voice script using dynamic CCAI incident data."""
        return (
            f"Hello. This is {self.name}, an automated accident notification assistant "
            f"developed by {self.developer}. Please note that this is a hackathon demonstration "
            f"and not a real emergency. "
            f"Our system has detected a {incident.severity} severity traffic incident at "
            f"{incident.location} at {incident.timestamp}, with {incident.vehicles_involved} "
            f"detected vehicles involved. "
            f"Please confirm that you acknowledge this demonstration notification."
        )

    def build_closing_script(self) -> str:
        """Return the closing message after the demo recipient acknowledges."""
        return (
            "Thank you for acknowledging this demonstration notification. "
            "No real emergency services have been contacted. Goodbye."
        )

    def initiate_demo_call(self, recipient: str, incident: IncidentReport) -> dict:
        """Prepare an outbound demo call for an authorized recipient."""
        if not self.is_authorized_recipient(recipient):
            raise PermissionError(
                f"Recipient '{recipient}' is not an authorized demonstration recipient."
            )

        return {
            "agent": self.name,
            "developer": self.developer,
            "mode": "demonstration",
            "recipient": recipient,
            "opening_script": self.build_opening_script(incident),
            "closing_script": self.build_closing_script(),
            "system_prompt": self.system_prompt,
        }
