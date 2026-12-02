"""One local, agent-only OpenAI wire observer. The customer simulator uses its own endpoint."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
from threading import Thread
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request

from tau2_policy import wire_reply


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@contextmanager
def agent_wire(endpoint, tracker):
    token = secrets.token_urlsafe(32)
    upstream = endpoint["endpoint"].removesuffix("/v1")
    opener = build_opener(ProxyHandler({}), NoRedirect())

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, data, mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def forward(self, payload=None, receipt=None):
            req = Request(upstream + self.path, data=payload, headers={"Content-Type":"application/json"})
            try:
                with opener.open(req, timeout=180) as res:
                    data, status, mime = res.read(), res.status, res.headers.get("Content-Type", "application/json")
            except HTTPError as exc:
                data, status, mime = exc.read(), exc.code, "application/json"
            except OSError:
                data, status, mime = b'{"error":{"message":"retail upstream unavailable"}}', 503, "application/json"
            if receipt is not None:
                receipt.update(status=status, wire_reply=wire_reply(data) if status==200 else None)
            self.reply(status, data, mime)

        def do_GET(self):
            if self.path not in ("/props", "/models", "/v1/models", "/health"):
                return self.reply(404,b"{}")
            self.forward()

        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + token:
                return self.reply(403,b"{}")
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= 8*1024*1024:
                    return self.reply(400,b"{}")
                body = json.loads(self.rfile.read(size))
                if body["model"] != endpoint["model"] or not isinstance(body["messages"], list):
                    return self.reply(400,b"{}")
                encoded, receipt = tracker.prepare(body)
            except (ValueError, TypeError, KeyError):
                return self.reply(400,b"{}")
            self.forward(encoded, receipt)

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield {**endpoint, "endpoint":f"http://127.0.0.1:{server.server_port}/v1", "api_key":token}
        finally:
            server.shutdown()
            thread.join()
