"""Standalone Bolna receiver. Custom header authentication plus provider API verification."""
import json
import os
import threading
import sqlite3
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.parse import quote
from dotenv import load_dotenv
from src.response_tracker import authenticate, apply, connect
from contextlib import closing


class BoundedWebhookServer(ThreadingHTTPServer):
    """Bound concurrent connections, including slow unauthenticated clients."""
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(*args, **kwargs)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


def reconcile_recent_calls(fetch= None):
    """Recover missed webhooks and delayed extraction through authenticated GET only."""
    from src.response_tracker import DB
    if os.environ.get('CCAI_FORCE_SIMULATION') == '1' or not DB.exists():
        return
    fetch = fetch or verified_execution
    with closing(connect()) as db:
        # Include completed calls because extraction may arrive after completion.
        executions = [r['execution'] for r in db.execute(
            'SELECT execution FROM calls ORDER BY rowid DESC LIMIT 50')]
    for execution in executions:
        try:
            actual = fetch(execution)
            if actual.get('id') == execution:
                apply(actual)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            logging.warning('Response reconciliation deferred; provider data unavailable or invalid.')


def reconciliation_loop(stop):
    while not stop.wait(60):
        reconcile_recent_calls()

def verified_execution(execution):
    request = Request("https://api.bolna.ai/executions/" + quote(execution, safe=""),
                      headers={"Authorization": "Bearer " + os.environ["BOLNA_API_KEY"]})
    with urlopen(request, timeout=10) as response:
        return json.load(response)

class Receiver(BaseHTTPRequestHandler):
    server_version = "CCAIWebhook"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def do_GET(self):
        self.send_error(404)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != "/bolna":
            self.send_error(404)
            return
        if not authenticate(self.headers.get("X-CCAI-Webhook-Secret", ""),
                            os.environ.get("CCAI_WEBHOOK_SECRET", "")):
            self.send_error(401)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 65536:
                raise ValueError()
            body = json.loads(self.rfile.read(size))
            execution = body["id"]
            if not isinstance(execution, str) or len(execution) > 128:
                raise ValueError()
            with closing(connect()) as db:
                known = db.execute("SELECT 1 FROM calls WHERE execution=?", (execution,)).fetchone()
            if known is None:
                self.send_error(409)
                return
            # Trust the authenticated API result rather than fields supplied to this endpoint.
            actual = verified_execution(execution)
            if actual["id"] != execution:
                raise ValueError()
            apply(actual)
        except (KeyError, TypeError, ValueError):
            self.send_error(400)
            return
        except (OSError, sqlite3.Error):
            self.send_error(503)
            return
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    load_dotenv()
    if len(os.environ.get("CCAI_WEBHOOK_SECRET", "")) < 32:
        raise SystemExit("Set CCAI_WEBHOOK_SECRET to a random secret of at least 32 characters.")
    stop = threading.Event()
    worker = threading.Thread(target=reconciliation_loop, args=(stop,), daemon=True)
    worker.start()
    try:
        BoundedWebhookServer(("127.0.0.1", 8504), Receiver).serve_forever()
    finally:
        stop.set()
