"""Live dashboard server: routing, SSE streaming, GPU lock, static-file containment (no GPU needed)."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from kvwear.dashboard import jobs, server


@pytest.fixture()
def srv(monkeypatch):
    def fake_job(p):
        yield {"type": "status", "text": "working"}
        yield {"type": "row", "n": int(p.get("n", 1))}

    def failing_job(p):
        yield {"type": "status", "text": "about to fail"}
        raise RuntimeError("boom")

    monkeypatch.setitem(jobs.JOBS, "fake", fake_job)
    monkeypatch.setitem(jobs.JOBS, "fail", failing_job)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _events(url):
    body = urllib.request.urlopen(url, timeout=10).read().decode()
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def test_sse_streams_job_events_then_end(srv):
    ev = _events(f"{srv}/api/run/fake?n=7")
    assert [e["type"] for e in ev] == ["status", "row", "end"]
    assert ev[1]["n"] == 7


def test_job_error_is_reported_and_lock_released(srv):
    ev = _events(f"{srv}/api/run/fail")
    assert ev[-2]["type"] == "error" and "boom" in ev[-2]["text"] and ev[-1]["type"] == "end"
    assert not server.GPU_LOCK.locked()


def test_busy_when_gpu_lock_held(srv):
    server.GPU_LOCK.acquire()
    try:
        ev = _events(f"{srv}/api/run/fake")
    finally:
        server.GPU_LOCK.release()
    assert ev[0]["type"] == "busy" and ev[-1]["type"] == "end"


def test_static_files_and_containment(srv):
    page = urllib.request.urlopen(f"{srv}/", timeout=10).read().decode()
    assert "kvwear live GPU" in page
    assert urllib.request.urlopen(f"{srv}/static/app.js", timeout=10).status == 200
    for bad in ("/static/../server.py", "/static/%2e%2e/server.py", "/api/run/nope"):
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(f"{srv}{bad}", timeout=10)
        assert ei.value.code == 404
