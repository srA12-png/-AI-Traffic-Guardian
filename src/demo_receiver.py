"""A loopback HTTP receiver for the Ledathon dashboard."""
import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@contextmanager
def demo_receiver():
    receipts = {}

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/alerts":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError
                message = json.loads(self.rfile.read(length))
                key = message["incident"]["incident_id"]
                if message["event"] != "accident_detected" or not isinstance(key, str):
                    raise ValueError
                receipts.setdefault(key, {
                    "received_at": datetime.now(timezone.utc).isoformat(),
                    "incident_id": key,
                    "incident": message["incident"],
                    "location": message["location"],
                })
            except (KeyError, TypeError, ValueError):
                self.send_error(400)
                return
            self.send_response(202)
            self.end_headers()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/alerts", receipts
        finally:
            server.shutdown()
            thread.join()
