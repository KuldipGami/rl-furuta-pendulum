"""Dashboard job manager + HTTP API, using a fake job instead of real training."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from dashboard.jobs import ROOT, Group, Job, registry
from dashboard.manager import JobManager
from dashboard.server import serve

FAKE = """
import csv, signal, sys, time, pathlib
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
total = int(sys.argv[2])
resume = "--resume" in sys.argv
start = 0
if resume and (out / "resume.pt").exists():
    start = int((out / "resume.pt").read_text())
signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))
with open(out / "progress.csv", "a" if resume else "w") as f:
    if not resume:
        f.write("step,success_rate,mean_return,wall_s\\n")
    for step in range(start + 1, total + 1):
        time.sleep(0.05)
        f.write(f"{step},{step / total},{step},{step * 0.05}\\n"); f.flush()
        (out / "resume.pt").write_text(str(step))
print("done")
"""


@pytest.fixture
def mgr(tmp_path):
    script = tmp_path / "scripts" / "fake_job.py"
    script.parent.mkdir()
    script.write_text(FAKE)
    out = tmp_path / "out"
    job = Job("fake", "fake job", [str(script), str(out), "60"], "sac", out, total=60, resumable=True)
    m = JobManager([Group("g", "d", [job])], state_dir=tmp_path / "state", python=Path(sys.executable), nice=0)
    yield m, job
    try:  # never leave a job behind
        m.stop(job)
    except RuntimeError:
        pass


def wait(pred, timeout=20.0):
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise TimeoutError
        time.sleep(0.1)


def test_registry_ids_unique_and_scripts_exist():
    groups = registry()
    jobs = [j for g in groups for j in g.jobs]
    assert len({j.id for j in jobs}) == len(jobs)
    for j in jobs:
        assert (ROOT / j.args[0]).exists(), j.args[0]
        assert j.kind in {"sac", "pilco", "robustness", "generic"}


def test_lifecycle_start_pause_continue_stop_resume_finish(mgr):
    m, job = mgr
    assert m.status(job) == "idle"
    m.start(job)
    wait(lambda: m.status(job) == "running")
    wait(lambda: job.progress_file.exists() and len(job.progress_file.read_text().splitlines()) > 3)

    m.pause(job)
    wait(lambda: m.status(job) == "paused")
    n = len(job.progress_file.read_text().splitlines())
    time.sleep(0.5)
    assert len(job.progress_file.read_text().splitlines()) == n  # really stopped

    m.cont(job)
    wait(lambda: len(job.progress_file.read_text().splitlines()) > n)

    m.stop(job)
    wait(lambda: m.status(job) == "stopped")
    assert m.can(job, "stopped")["resume"]
    stopped_at = int(job.resume_file.read_text())

    m.start(job, resume=True)
    wait(lambda: m.status(job) == "finished", timeout=30)
    steps = [int(line.split(",")[0]) for line in job.progress_file.read_text().splitlines()[1:]]
    assert steps == list(range(1, 61)) and stopped_at < 60
    log = m.log_tail(job.id)
    assert "=== start" in log and "=== resume" in log and "done" in log


def test_stop_while_paused_still_terminates(mgr):
    m, job = mgr
    m.start(job)
    wait(lambda: m.status(job) == "running")
    m.pause(job)
    wait(lambda: m.status(job) == "paused")
    m.stop(job)
    wait(lambda: m.status(job) == "stopped")


def test_progress_parsing_and_eta(mgr):
    m, job = mgr
    job.out_dir.mkdir(parents=True)
    job.progress_file.write_text("step,success_rate,mean_return,wall_s\n10,0.5,100,5\n30,1.0,400,15\n")
    p = m.progress(job, "running")
    assert p["done"] == 30 and p["pct"] == pytest.approx(50.0)
    assert p["eta_s"] == pytest.approx(15 / 30 * 30)
    assert p["metrics"]["success"] == 1.0 and p["history"]["x"] == [10, 30]
    assert "eta_s" not in m.progress(job, "paused")


def test_interrupted_when_killed_without_exit_code(mgr, tmp_path):
    m, job = mgr
    state = {job.id: {"pgid": 2**22 - 7, "started": 0, "resume": False}}  # no such group
    (tmp_path / "state" / "state.json").write_text(json.dumps(state))
    assert m.status(job) == "interrupted"


def test_cannot_start_twice(mgr):
    m, job = mgr
    m.start(job)
    wait(lambda: m.status(job) == "running")
    with pytest.raises(RuntimeError):
        m.start(job)


def test_http_api(mgr):
    m, job = mgr
    httpd = serve(0, m)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "Experiment Dashboard" in html
        snap = json.load(urllib.request.urlopen(base + "/api/status"))
        assert snap["groups"][0]["jobs"][0]["status"] == "idle" and "system" in snap

        def post(path, body):
            req = urllib.request.Request(base + path, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                return json.load(urllib.request.urlopen(req))
            except urllib.error.HTTPError as e:
                return json.load(e)

        assert post("/api/action", {"id": "fake", "action": "start"})["results"]["fake"] == "ok"
        wait(lambda: m.status(job) == "running")
        assert post("/api/action", {"group": "g", "action": "stop"})["results"]["fake"] == "ok"
        wait(lambda: m.status(job) == "stopped")
        assert post("/api/action", {"id": "nope", "action": "start"})["results"]["nope"] != "ok"
        assert "error" in post("/api/external", {"pid": 1, "action": "stop"})  # not a project script
        log = json.load(urllib.request.urlopen(base + "/api/log?id=fake"))
        assert "=== start" in log["text"]
    finally:
        httpd.shutdown()
