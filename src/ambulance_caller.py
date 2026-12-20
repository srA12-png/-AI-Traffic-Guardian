"""Location-aware emergency response notifications."""

import json
import logging
import math
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import urlparse
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.call_ledger import claim_call, release_call

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger("AccidentPipeline")

BOLNA_CALL_API_URL = "https://api.bolna.ai/call"
_EMERGENCY_NUMBERS = {"911", "112", "999", "100", "101", "102", "108"}
_dispatched_lock = threading.Lock()
_dispatched_incidents: Set[str] = set()


def resolve_location(location: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate configured GPS/camera coordinates for an incident."""
    location = location or {}
    latitude = location.get("latitude")
    longitude = location.get("longitude")
    if latitude is None and longitude is None:
        return {
            "status": "unavailable",
            "latitude": None,
            "longitude": None,
            "label": location.get("label"),
            "source": location.get("source"),
        }
    if latitude is None or longitude is None:
        raise ValueError("Both latitude and longitude are required for an incident location.")

    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Incident coordinates must be numeric.") from exc

    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise ValueError("Incident coordinates are outside valid latitude/longitude ranges.")

    return {
        "status": "identified",
        "latitude": latitude,
        "longitude": longitude,
        "label": location.get("label"),
        "source": location.get("source") or "configured",
    }


def _send_webhook(webhook_url: str, incident: Dict[str, Any], location: Dict[str, Any],
                  response: Dict[str, Any]) -> None:
    payload = {
        "event": "accident_detected",
        "incident": incident,
        "location": location,
        "workflow": response,
    }
    request = Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as result:
            response["status"] = "sent" if 200 <= result.status < 300 else "failed"
            response["http_status"] = result.status
            if response["status"] == "failed":
                logger.error("Emergency webhook returned HTTP %s.", result.status)
    except Exception as exc:
        response["status"] = "failed"
        response["error"] = "Emergency webhook request failed."
        logger.error("Emergency webhook request failed (%s).", type(exc).__name__)


def dispatch_ambulance_async(
    incident: Dict[str, Any],
    location: Dict[str, Any],
    webhook_url: Optional[str] = None,
) -> Tuple[Dict[str, Any], Optional[threading.Thread]]:
    """Create an incident workflow and optionally notify a configured dispatch platform."""
    if webhook_url is None:
        webhook_url = os.environ.get("EMERGENCY_WEBHOOK_URL")

    response: Dict[str, Any] = {
        "workflow": "ambulance_dispatch",
        "initiated_at": datetime.now(timezone.utc).isoformat(),
        "status": "simulated",
        "location": location,
    }
    if webhook_url and location["status"] != "identified":
        response["status"] = "blocked_missing_location"
        logger.error("Emergency notification not sent: incident location is unavailable.")
        return response, None
    if not webhook_url:
        logger.warning(
            "SIMULATED emergency response: %s accident at %s.",
            incident.get("severity", "unknown-severity"),
            location.get("label") or (
                f'{location.get("latitude")}, {location.get("longitude")}'
                if location["status"] == "identified" else "unknown location"
            ),
        )
        return response, None

    parsed_url = urlparse(webhook_url)
    local_demo = parsed_url.scheme == "http" and parsed_url.hostname == "127.0.0.1" and parsed_url.path == "/alerts"
    if not local_demo and (parsed_url.scheme != "https" or not parsed_url.netloc):
        response["status"] = "failed"
        response["error"] = "Emergency webhook URL must be a valid HTTPS URL."
        logger.error("Emergency webhook URL must be a valid HTTPS URL.")
        return response, None

    response["status"] = "queued"
    thread = threading.Thread(
        target=_send_webhook,
        args=(webhook_url, incident, location, response),
        name="emergency-webhook",
    )
    thread.start()
    return response, thread


def reset_dispatched_incidents() -> None:
    """Clear the deduplication cache of dispatched serious incidents."""
    with _dispatched_lock:
        _dispatched_incidents.clear()


def _build_incident_key(incident: Dict[str, Any], location: Dict[str, Any]) -> str:
    """Build a stable deduplication key for a serious accident."""
    if incident.get("incident_id"):
        return str(incident["incident_id"])
    return (
        f"{incident.get('severity', 'UNKNOWN')}:"
        f"{incident.get('frame_idx', incident.get('timestamp', 'na'))}:"
        f"{location.get('latitude')}:{location.get('longitude')}"
    )


def trigger_bolna_demo_call(
    incident: Dict[str, Any],
    location: Dict[str, Any],
    simulation_mode: Optional[bool] = None,
    settings: Optional[Dict[str, str]] = None,
    fingerprint: Optional[str] = None,
) -> Dict[str, Any]:
    """Trigger one authorized Bolna AI demonstration call per serious accident.

    Credentials are read from environment variables:
      - BOLNA_API_KEY
      - BOLNA_AGENT_ID
      - BOLNA_DEMO_RECIPIENT_PHONE
      - BOLNA_FROM_PHONE (optional)
      - BOLNA_SIMULATION_MODE (default: "true")
    """
    env = os.environ if settings is None else settings
    severity = str(incident.get("severity", "")).upper()
    if severity != "SERIOUS":
        logger.info("Bolna demo call skipped: severity=%s is not SERIOUS.", severity or "UNKNOWN")
        return {"status": "skipped_non_serious", "severity": severity}

    if simulation_mode is None:
        simulation_mode = env.get("BOLNA_SIMULATION_MODE", "true").lower() != "false"

    incident_key = _build_incident_key(incident, location)
    with _dispatched_lock:
        if incident_key in _dispatched_incidents:
            logger.info("Duplicate Bolna demo call prevented for incident %s.", incident_key)
            return {"status": "skipped_duplicate", "incident_key": incident_key}

    recipient_phone = env.get("BOLNA_DEMO_RECIPIENT_PHONE", "").strip()
    normalized_digits = "".join(ch for ch in recipient_phone if ch.isdigit())
    if normalized_digits in _EMERGENCY_NUMBERS:
        msg = f"[BOLNA] Blocked call: emergency number {recipient_phone} is not permitted."
        logger.error(msg)
        print(msg)
        return {"status": "blocked_emergency_number", "incident_key": incident_key}

    location_text = location.get("label") or (
        f"{location.get('latitude')}, {location.get('longitude')}"
        if location.get("status") == "identified"
        else None
    )
    timestamp = incident.get("timestamp") or datetime.now(timezone.utc).isoformat()
    raw_vehicles = incident.get("vehicles_involved", incident.get("vehicle_count"))
    vehicles_involved = int(raw_vehicles) if raw_vehicles is not None else None

    camera = location.get("label") or "unavailable"
    coordinates = (f"Latitude {location['latitude']:.6f}. Longitude {location['longitude']:.6f}."
                   if location.get("status") == "identified" else "Coordinates are unavailable.")
    vehicle_message = (f"Vehicles detected in the crash: {vehicles_involved}."
                       if vehicles_involved is not None else "The vehicle count is unavailable.")
    incident_message = (
        "Hello, hospital emergency response team. This is the Traffic Guardian AI incident reporting system. "
        "This is a Ledathon simulation. Traffic Guardian detected a road accident. "
        f"Reporting camera: {camera}. {coordinates} {vehicle_message} "
        f"Estimated crash severity: {severity.lower()}. "
        "For this drill, please dispatch an ambulance for the patient as soon as possible."
    )
    from src.response_tracker import PROMPT
    user_data = {
        "incident_id": incident.get("incident_id"),
        "response_collection_instructions": PROMPT,
        "incident_message": incident_message,
        "camera": camera,
        "location": location_text,
        "timestamp": timestamp,
        "latitude": location.get("latitude"),
        "longitude": location.get("longitude"),
        "severity": severity,
        "vehicles_involved": vehicles_involved,
        "demonstration_only": True,
    }

    if simulation_mode:
        with _dispatched_lock:
            if incident_key in _dispatched_incidents:
                return {"status": "skipped_duplicate", "incident_key": incident_key}
            _dispatched_incidents.add(incident_key)
        msg = (
            f"[BOLNA][SIMULATED] Demo call for {severity} accident "
            f"(location={location_text or 'unavailable'}, vehicles={vehicles_involved if vehicles_involved is not None else 'unknown'})."
        )
        logger.info(msg)
        print(msg)
        return {
            "status": "simulated",
            "incident_key": incident_key,
            "user_data": user_data,
        }

    api_key = env.get("BOLNA_API_KEY", "").strip()
    agent_id = env.get("BOLNA_AGENT_ID", "").strip()
    from_phone = env.get("BOLNA_FROM_PHONE", "").strip()

    if not api_key or not agent_id or not recipient_phone:
        msg = "[BOLNA][FAILED] Missing BOLNA_API_KEY, BOLNA_AGENT_ID, or BOLNA_DEMO_RECIPIENT_PHONE."
        logger.error(msg)
        print(msg)
        return {"status": "failed_missing_config", "incident_key": incident_key}

    if not re.fullmatch(r"\+[1-9][0-9]{7,14}", recipient_phone):
        return {"status": "failed_invalid_recipient", "incident_key": incident_key}

    payload: Dict[str, Any] = {
        "agent_id": agent_id,
        "recipient_phone_number": recipient_phone,
        "user_data": user_data,
    }
    if from_phone:
        payload["from_phone_number"] = from_phone

    request = Request(
        BOLNA_CALL_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    ledger = env.get("BOLNA_CALL_LEDGER_PATH", "output/call_ledger.sqlite3")
    with _dispatched_lock:
        if incident_key in _dispatched_incidents:
            return {"status": "skipped_duplicate", "incident_key": incident_key}
        _dispatched_incidents.add(incident_key)
    try:
        claim = claim_call(ledger, fingerprint, recipient_phone) if fingerprint else None
    except (OSError, sqlite3.Error):
        with _dispatched_lock:
            _dispatched_incidents.discard(incident_key)
        logger.exception("Could not reserve a live Bolna call.")
        return {"status": "failed_call_ledger", "incident_key": incident_key}
    if fingerprint and not claim:
        return {"status": "skipped_duplicate_clip", "incident_key": incident_key}

    try:
        with urlopen(request, timeout=10) as result:
            raw_body = result.read().decode("utf-8") if hasattr(result, "read") else "{}"
            body = json.loads(raw_body or "{}")
            call_status = "initiated" if 200 <= result.status < 300 and body.get("execution_id") else "delivery_unknown"
            if call_status == "initiated":
                from src.response_tracker import register
                try:
                    register(incident["incident_id"], body["execution_id"], agent_id, "authorized_demo")
                except (OSError, sqlite3.Error, ValueError):
                    logger.exception("Call accepted but response tracking registration failed")

                msg = (
                    f"[BOLNA][INITIATED] Demo call accepted by Bolna API "
                    f"(HTTP {result.status}, execution_id={body.get('execution_id')})."
                )
                logger.info(msg)
                print(msg)
            else:
                msg = f"[BOLNA][FAILED] Bolna API returned HTTP {result.status}."
                logger.error(msg)
                print(msg)
            return {
                "status": call_status,
                "http_status": result.status,
                "execution_id": body.get("execution_id"),
                "incident_key": incident_key,
                "user_data": user_data,
            }
    except HTTPError as exc:
        if exc.code in {400, 401, 403, 404, 422, 429}:
            if claim:
                try:
                    release_call(ledger, claim)
                except (OSError, sqlite3.Error):
                    logger.exception("Could not release the rejected Bolna call.")
            with _dispatched_lock:
                _dispatched_incidents.discard(incident_key)
        state = "failed" if 400 <= exc.code < 500 and exc.code != 408 else "delivery_unknown"
        logger.warning("Bolna call request returned HTTP %s.", exc.code)
        return {"status": state, "http_status": exc.code, "incident_key": incident_key}
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("Bolna call delivery could not be confirmed (%s).", type(exc).__name__)
        return {"status": "delivery_unknown", "incident_key": incident_key}
