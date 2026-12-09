"""kvwear live GPU dashboard.

    bash linux/cuda_env.sh python -m kvwear.dashboard           # then open http://localhost:8765

Standard library only (http.server + Server-Sent Events): every benchmark runs live on the GPU
when its button is pressed and its results stream to the page one kernel at a time. GPU jobs run
one at a time (a lock), so measurements never overlap; telemetry (nvidia-smi) is polled
independently. Binds to 127.0.0.1 by default; WSL2 forwards it to the Windows browser.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import jobs

STATIC = Path(__file__).resolve().parent / "static"
GPU_LOCK = threading.Lock()
_info_cache: dict = {}


def _json_default(o):
    try:
        return float(o)
    except Exception:
        return str(o)


class Handler(BaseHTTPRequestHandler):
    server_version = "kvwear-dashboard"

    def log_message(self, fmt, *args):      # keep the console quiet; errors are still printed
        pass

    # ------------------------------------------------------------------ helpers
    def _send_json(self, obj, code=200):
        body = json.dumps(obj, default=_json_default).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.is_file() or STATIC not in path.resolve().parents:
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, obj) -> bool:
        try:
            self.wfile.write(b"data: " + json.dumps(obj, default=_json_default).encode() + b"\n\n")
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    # ------------------------------------------------------------------ routes
    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        params = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if path in ("/", "/index.html"):
                return self._send_file(STATIC / "index.html")
            if path in ("/advanced", "/advanced.html"):
                return self._send_file(STATIC / "advanced.html")
            if path == "/api/results":
                return self._send_json(jobs.results_summary())
            if path.startswith("/static/"):
                return self._send_file(STATIC / path[len("/static/"):])
            if path == "/api/info":
                if "info" not in _info_cache:
                    with GPU_LOCK:
                        _info_cache["info"] = jobs.device_info()
                return self._send_json({"device": _info_cache["info"], "saved": jobs.saved_roofline()})
            if path == "/api/telemetry":
                return self._send_json(jobs.telemetry())
            if path == "/api/occupancy":
                with GPU_LOCK:
                    return self._send_json(jobs.occupancy())
            if path.startswith("/api/run/"):
                return self._run(path[len("/api/run/"):], params)
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as ex:      # pragma: no cover - surfaced to the page
            traceback.print_exc()
            try:
                self._send_json({"error": f"{type(ex).__name__}: {ex}"}, 500)
            except Exception:
                pass

    def _run(self, name: str, params: dict):
        job = jobs.JOBS.get(name)
        if job is None:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        if not GPU_LOCK.acquire(blocking=False):
            self._sse({"type": "busy", "text": "another GPU job is running; try again when it finishes"})
            self._sse({"type": "end"})
            return
        gen = None
        try:
            gen = job(params)
            for ev in gen:
                if not self._sse(ev):
                    break                       # browser went away: stop measuring
            self._sse({"type": "end"})
        except Exception as ex:
            traceback.print_exc()
            self._sse({"type": "error", "text": f"{type(ex).__name__}: {ex}"})
            self._sse({"type": "end"})
        finally:
            if gen is not None:
                gen.close()
            GPU_LOCK.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    print("building / loading the CUDA extension...", flush=True)
    _info_cache["info"] = jobs.device_info()
    httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    httpd.daemon_threads = True
    print(f"kvwear dashboard on http://localhost:{a.port}  ({_info_cache['info']['name']})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
