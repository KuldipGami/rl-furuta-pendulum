"""Local experiment dashboard: start/pause/continue/stop/resume jobs, live progress.

    uv run python -m dashboard.server            # http://127.0.0.1:8765
    uv run python -m dashboard.server --port 9000

Standard library only. Binds to 127.0.0.1; the browser can only act on jobs
defined in dashboard/jobs.py and on project scripts already running.
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .manager import JobManager, signal_external

STATIC = Path(__file__).resolve().parent / "static"


def make_handler(manager: JobManager):
    action_lock = threading.Lock()  # one state-changing request at a time

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=HTTPStatus.OK):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(HTTPStatus.OK, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/status":
                return self._json(manager.snapshot())
            if url.path == "/api/log":
                q = parse_qs(url.query)
                job_id = q.get("id", [""])[0]
                if job_id not in manager.jobs:
                    return self._json({"error": "unknown job"}, HTTPStatus.NOT_FOUND)
                return self._json({"id": job_id, "text": manager.log_tail(job_id, int(q.get("n", ["200"])[0]))})
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            url = urlparse(self.path)
            try:
                with action_lock:
                    return self._post(url)
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

        def _post(self, url):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                action = body.get("action")
                if url.path == "/api/action":
                    if "id" in body:
                        ids = [body["id"]]
                    else:  # a group action, optionally limited to some of its jobs
                        group_ids = self._group_ids(body.get("group"))
                        ids = [i for i in body.get("ids", group_ids) if i in group_ids]
                    results = {}
                    for job_id in ids:
                        try:
                            manager.act(job_id, action)
                            results[job_id] = "ok"
                        except Exception as e:  # noqa: BLE001 - report per job
                            results[job_id] = str(e)
                    return self._json({"results": results})
                if url.path == "/api/external":
                    signal_external(int(body["pid"]), action)
                    return self._json({"ok": True})
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def _group_ids(self, name):
            for g in manager.groups:
                if g.name == name:
                    return [j.id for j in g.jobs]
            raise KeyError(f"unknown group {name!r}")

    return Handler


def serve(port: int = 8765, manager: JobManager | None = None) -> ThreadingHTTPServer:
    manager = manager or JobManager()
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(manager))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    # Jobs are our children while we run; let the kernel reap them (exit codes go to files).
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        httpd = serve(args.port)
    except OSError as e:
        if e.errno != 98:  # EADDRINUSE
            raise
        raise SystemExit(f"Port {args.port} is already in use, probably by another dashboard.\n"
                         f"Open http://127.0.0.1:{args.port} or start one on another port: "
                         f"uv run python -m dashboard.server --port {args.port + 1}")
    print(f"dashboard on http://127.0.0.1:{args.port}  (Ctrl+C to quit; jobs keep running)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
