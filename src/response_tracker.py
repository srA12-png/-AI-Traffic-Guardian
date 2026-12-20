"""Persistent, authenticated response records. Call completion never implies dispatch."""
import hashlib
import hmac
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB = Path("output/emergency_response.sqlite3")
PROMPT = """For this authorized demonstration, ask whether the recipient acknowledges the incident,
whether an ambulance is available, whether dispatch is explicitly confirmed, and the stated ETA.
Ask whether the ambulance is en route or has arrived only as a reported fact.
Never infer dispatch from answering or acknowledgment. Do not invent an ETA or coordinates.
Repeat that this is a simulation and record unknown for information the recipient does not provide."""


def connect(path=DB):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS calls(
      execution TEXT PRIMARY KEY, incident TEXT NOT NULL, agent TEXT NOT NULL,
      mode TEXT NOT NULL, updated TEXT NOT NULL DEFAULT '');
    CREATE TABLE IF NOT EXISTS response_events(
      id INTEGER PRIMARY KEY, execution TEXT NOT NULL, stamp TEXT NOT NULL,
      status TEXT NOT NULL, details TEXT NOT NULL, UNIQUE(execution,stamp,status));
    """)
    return db


def register(incident, execution, agent, mode, path=DB):
    if not all(isinstance(x, str) and x for x in (incident, execution, agent)):
        raise ValueError("Missing call identity")
    with closing(connect(path)) as db, db:
        db.execute("INSERT OR IGNORE INTO calls(execution,incident,agent,mode) VALUES(?,?,?,?)",
                   (execution, incident, agent, mode))


def apply(payload, path=DB):
    execution = payload["id"]
    stamp = payload["updated_at"]
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timestamp must include timezone")
    stamp = parsed.astimezone(timezone.utc).isoformat()
    status = payload["status"]
    allowed = {"queued", "initiated", "ringing", "in-progress", "call-disconnected",
               "completed", "no-answer", "busy", "failed", "canceled", "stopped", "error", "balance-low"}
    if status not in allowed:
        raise ValueError("Invalid call status")
    extracted = payload.get('extracted_data') or {}
    if not isinstance(extracted, dict):
        raise ValueError('Invalid extraction format')
    fields = extracted.get("CCAI Response", {})
    if not isinstance(fields, dict):
        raise ValueError('Invalid response fields')
    values = {}
    for name, choices in {
        "acknowledged": {"yes", "no", "unknown"},
        "ambulance_available": {"yes", "no", "unknown"},
        "dispatch_status": {"pending", "reported", "en_route", "arrived", "unknown"},
    }.items():
        value = fields.get(name, {})
        value = value.get("objective", "unknown") if isinstance(value, dict) else value
        if value not in choices:
            raise ValueError("Invalid structured response")
        values[name] = value
    eta = fields.get("eta_minutes", {})
    eta = eta.get("subjective") if isinstance(eta, dict) else eta
    if isinstance(eta, str) and eta.strip().lower() in ('', 'unknown', 'unavailable'):
        eta = None
    if eta is not None:
        if isinstance(eta, bool) or not str(eta).isdigit() or not 0 <= int(eta) <= 1440:
            raise ValueError("Invalid ETA")
        values["reported_eta_minutes"] = int(eta)
    if values["ambulance_available"] == "no" and values["dispatch_status"] in {"reported", "en_route", "arrived"}:
        raise ValueError("Contradictory response")
    stages = [status]
    if status == "completed":
        if values["acknowledged"] == "yes":
            stages.append("acknowledged")
        if values["ambulance_available"] == "no":
            stages.append("unavailable")
        elif values["dispatch_status"] != "unknown":
            stages.append({"pending": "dispatch_pending", "reported": "dispatch_reported",
                           "en_route": "en_route", "arrived": "arrived"}[values["dispatch_status"]])
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        call = db.execute("SELECT * FROM calls WHERE execution=?", (execution,)).fetchone()
        if call is None or payload.get("agent_id") != call["agent"]:
            raise ValueError("Unknown execution or mismatched agent")
        if stamp < call["updated"]:
            return False
        terminal = {'completed', 'no-answer', 'busy', 'failed', 'canceled', 'stopped', 'error', 'balance-low'}
        latest = db.execute('SELECT status FROM response_events WHERE execution=? ORDER BY stamp DESC,id DESC',
                            (execution,)).fetchall()
        if any(row['status'] in terminal for row in latest) and status not in terminal:
            return False
        prior = db.execute('SELECT details FROM response_events WHERE execution=? AND stamp=?',
                           (execution, stamp)).fetchall()
        for row in prior:
            old_values = json.loads(row['details'])
            if any(old_values.get(key) not in (None, 'unknown', value) and value not in (None, 'unknown')
                   for key, value in values.items()):
                raise ValueError('Conflicting response at the same provider timestamp')
        changed = False
        for stage in stages:
            old = db.execute('SELECT details FROM response_events WHERE execution=? AND stamp=? AND status=?',
                             (execution, stamp, stage)).fetchone()
            if old:
                # Equal-time retries can add missing extraction fields, never erase known facts.
                merged = json.loads(old['details'])
                for key, value in values.items():
                    if merged.get(key) in (None, 'unknown') and value not in (None, 'unknown'):
                        merged[key] = value
                if merged != json.loads(old['details']):
                    db.execute('UPDATE response_events SET details=? WHERE execution=? AND stamp=? AND status=?',
                               (json.dumps(merged), execution, stamp, stage))
                    changed = True
            else:
                db.execute("INSERT INTO response_events(execution,stamp,status,details) VALUES(?,?,?,?)",
                           (execution, stamp, stage, json.dumps(values)))
                changed = True
        db.execute("UPDATE calls SET updated=? WHERE execution=?", (stamp, execution))
    return changed


def latest_call_status(execution, path=DB):
    if not Path(path).exists():
        return None
    with closing(connect(path)) as db:
        row = db.execute("""SELECT status FROM response_events WHERE execution=? AND status IN
            ('queued','initiated','ringing','in-progress','call-disconnected','completed',
             'no-answer','busy','failed','canceled','stopped','error','balance-low')
            ORDER BY stamp DESC,id DESC LIMIT 1""", (execution,)).fetchone()
        return row['status'] if row else None


def history(path=DB):
    with closing(connect(path)) as db:
        return [dict(r) for r in db.execute("""SELECT calls.incident,calls.mode,
            response_events.* FROM response_events JOIN calls USING(execution)
            ORDER BY stamp,id""")]


def authenticate(provided, secret):
    return bool(secret and len(secret) >= 32 and hmac.compare_digest(provided, secret))
