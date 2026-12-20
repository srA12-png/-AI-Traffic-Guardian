"""Durable claims for live demo calls across uploads and processes."""
import hashlib
from contextlib import closing
from pathlib import Path
import sqlite3


def call_fingerprint(video_path, occurrence=None):
    with Path(video_path).open("rb") as video:
        digest = hashlib.file_digest(video, "sha256").hexdigest()
    return digest if occurrence is None else f"{digest}:{occurrence}"


def claim_call(ledger_path, fingerprint, recipient):
    # Store a digest of the combined clip and destination, without phone numbers.
    key = hashlib.sha256(f"{fingerprint}:{recipient}".encode()).hexdigest()
    ledger = Path(ledger_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger, timeout=5)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS call_claims (fingerprint TEXT PRIMARY KEY)")
        inserted = connection.execute("INSERT OR IGNORE INTO call_claims VALUES (?)", (key,))
        return key if inserted.rowcount == 1 else None


def release_call(ledger_path, key):
    with closing(sqlite3.connect(ledger_path, timeout=5)) as connection, connection:
        connection.execute("DELETE FROM call_claims WHERE fingerprint = ?", (key,))
