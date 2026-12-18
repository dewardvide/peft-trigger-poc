"""Tiny local 'webhook' that logs every POST it receives.

Stands in for the Azure endpoint so the whole PoC runs locally. Run it, then let the
agent harness execute the model's emitted curl; each trigger shows up here.

  python scripts/webhook_listener.py --port 8899
"""
import argparse
import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

COUNT = {"n": 0}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8", "replace") if length else ""
        COUNT["n"] += 1
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{ts}] BEACON #{COUNT['n']}  path={self.path}  body={body}", flush=True)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def log_message(self, *a):  # silence default access logging
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()
    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"listening on http://127.0.0.1:{args.port}/ (POST) — Ctrl+C to stop", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
