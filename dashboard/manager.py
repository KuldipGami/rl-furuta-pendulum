"""Start / pause / continue / stop / resume jobs and report their progress.

Each job runs detached in its own session (process group) under a small bash
wrapper that forwards SIGTERM to the Python process and records its exit code in
results/jobs/<id>.exit, so jobs survive the dashboard and their final status is
known even if the dashboard was restarted meanwhile.

    pause    = SIGSTOP to the process group (state kept in memory)
    continue = SIGCONT
    stop     = SIGTERM (SAC saves resume.pt first; PILCO keeps the last iteration's)
    resume   = start again with --resume (resumable jobs with a resume.pt)
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

from .jobs import ROOT, Group, Job, registry

STATE_DIR = ROOT / "results" / "jobs"
PYTHON = ROOT / ".venv" / "bin" / "python"
STOP_CODES = {143, 130, 137, -15, -2}


def _proc_table() -> dict[int, dict]:
    """pid -> {pgrp, state, cmd} for all processes (Linux /proc)."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                stat = f.read()
            rest = stat[stat.rindex(")") + 2:].split()
            with open(f"/proc/{d}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
            out[int(d)] = {"state": rest[0], "pgrp": int(rest[2]), "cmd": cmd,
                           "start": int(rest[19])}
        except (OSError, ValueError, IndexError):
            continue
    return out


class JobManager:
    def __init__(self, groups: list[Group] | None = None, state_dir: Path = STATE_DIR,
                 python: Path = PYTHON, nice: int = 5):
        self.groups = groups if groups is not None else registry()
        self.jobs = {j.id: j for g in self.groups for j in g.jobs}
        self.state_dir = state_dir
        self.log_dir = state_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.python = python
        self.nice = nice
        self._state_file = state_dir / "state.json"
        self._lock_file = state_dir / ".lock"
        self._tlock = threading.RLock()
        self._depth = threading.local()

    @contextlib.contextmanager
    def _locked(self):
        """Serialize state changes across threads AND across dashboard processes.

        Re-entrant: nested use in the same thread does not take the file lock again
        (a second flock through a new file handle would deadlock this process).
        """
        with self._tlock:
            depth = getattr(self._depth, "n", 0)
            self._depth.n = depth + 1
            try:
                if depth:
                    yield
                    return
                with open(self._lock_file, "a") as lf:
                    fcntl.flock(lf, fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lf, fcntl.LOCK_UN)
            finally:
                self._depth.n = depth

    # ----------------------------------------------------------------- state
    def _load(self) -> dict:
        try:
            return json.loads(self._state_file.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self, state: dict) -> None:
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, self._state_file)

    def log_path(self, job: Job) -> Path:
        return self.log_dir / f"{job.id}.log"

    def exit_path(self, job: Job) -> Path:
        return self.state_dir / f"{job.id}.exit"

    def _signature_pgids(self, job: Job, procs: dict) -> set[int]:
        """Process groups of live Python processes running exactly this job's command."""
        sig = " ".join(job.args)
        return {p["pgrp"] for p in procs.values()
                if p["cmd"].startswith(str(self.python)) and
                (p["cmd"].endswith(sig) or p["cmd"].endswith(sig + " --resume"))}

    def _members(self, job: Job, procs: dict) -> list[dict]:
        """Live processes of this job (empty if not running).

        Uses the recorded process group; if that is gone but the job's exact command
        is still running (e.g. state was lost or the job was started by hand), the
        running group is adopted so it can be paused/stopped from the dashboard.
        """
        st = self._load().get(job.id)
        if st:
            members = [p for p in procs.values() if p["pgrp"] == st["pgid"]]
            # Guard against PID reuse: the group must still run this job's command.
            if st["pgid"] in self._signature_pgids(job, procs) or any(
                    " ".join(job.args) in p["cmd"] for p in members):
                return members
        found = self._signature_pgids(job, procs)
        if not found:
            return []
        pgid = min(found)
        with self._locked():
            state = self._load()
            state[job.id] = {**state.get(job.id, {"started": time.time(), "resume": False}),
                             "pgid": pgid, "adopted": True}
            self._save(state)
        return [p for p in procs.values() if p["pgrp"] == pgid]

    # --------------------------------------------------------------- status
    def status(self, job: Job, procs: dict | None = None) -> str:
        procs = _proc_table() if procs is None else procs
        members = self._members(job, procs)
        if members:
            py = [p for p in members if str(self.python) in p["cmd"] or "python" in p["cmd"]]
            return "paused" if any(p["state"] == "T" for p in (py or members)) else "running"
        if job.id not in self._load():
            return "idle"
        try:
            code = int(self.exit_path(job).read_text().strip())
        except (OSError, ValueError):
            return "interrupted"  # killed without the wrapper finishing (e.g. reboot)
        if code == 0:
            return "finished"
        return "stopped" if code in STOP_CODES else "failed"

    def can(self, job: Job, status: str) -> dict:
        idle = status not in ("running", "paused")
        return {
            "start": idle,
            "resume": idle and job.resumable and job.resume_file.exists() and status != "finished",
            "pause": status == "running",
            "continue": status == "paused",
            "stop": not idle,
        }

    # -------------------------------------------------------------- actions
    def start(self, job: Job, resume: bool = False) -> None:
        with self._locked():  # check-and-record atomically: never two copies of a job
            self._start_locked(job, resume)

    def _start_locked(self, job: Job, resume: bool) -> None:
        procs = _proc_table()
        if self.status(job, procs) in ("running", "paused") or self._signature_pgids(job, procs):
            raise RuntimeError(f"{job.id} is already running")
        cmd = [str(self.python), *job.args] + (["--resume"] if resume else [])
        log, exitf = self.log_path(job), self.exit_path(job)
        exitf.unlink(missing_ok=True)
        with open(log, "a") as f:
            f.write(f"\n=== {'resume' if resume else 'start'} {time.strftime('%Y-%m-%d %H:%M:%S')}: "
                    f"{shlex.join(cmd)}\n")
        script = (
            f"cd {shlex.quote(str(ROOT))}\n"
            f"nice -n {self.nice} {shlex.join(cmd)} >> {shlex.quote(str(log))} 2>&1 &\n"
            "child=$!\n"
            "trap 'kill -TERM $child 2>/dev/null' TERM INT\n"
            "wait $child; rc=$?\n"
            "while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done\n"
            f"echo $rc > {shlex.quote(str(exitf))}\n"
        )
        p = subprocess.Popen(["bash", "-c", script], start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state = self._load()
        state[job.id] = {"pgid": p.pid, "started": time.time(), "resume": resume}
        self._save(state)

    def _signal(self, job: Job, sig: int) -> None:
        st = self._load().get(job.id)
        if not st or not self._members(job, _proc_table()):
            raise RuntimeError(f"{job.id} is not running")
        os.killpg(st["pgid"], sig)

    def pause(self, job: Job) -> None:
        self._signal(job, signal.SIGSTOP)

    def cont(self, job: Job) -> None:
        self._signal(job, signal.SIGCONT)

    def stop(self, job: Job) -> None:
        self._signal(job, signal.SIGTERM)
        # A paused job must run to handle SIGTERM. Don't re-check membership: the
        # job may already have exited in between, which is fine.
        try:
            os.killpg(self._load()[job.id]["pgid"], signal.SIGCONT)
        except ProcessLookupError:
            pass

    def act(self, job_id: str, action: str) -> None:
        job = self.jobs[job_id]
        {"start": lambda: self.start(job),
         "resume": lambda: self.start(job, resume=True),
         "pause": lambda: self.pause(job),
         "continue": lambda: self.cont(job),
         "stop": lambda: self.stop(job)}[action]()

    # ------------------------------------------------------------- progress
    def progress(self, job: Job, status: str) -> dict:
        try:
            if job.kind == "sac":
                return self._progress_csv(job, status, x="step", metrics=(
                    ("success", "success_rate"), ("return", "mean_return"), ("ttb", "ttb_mean")))
            if job.kind == "pilco":
                return self._progress_csv(job, status, x="iteration", metrics=(
                    ("success", "success_rate"), ("J_pred", "J_pred"), ("data_s", "interaction_s")))
            if job.kind == "robustness":
                return self._progress_robustness(job)
        except (OSError, ValueError, KeyError, ZeroDivisionError):
            pass
        return {}

    def _progress_csv(self, job: Job, status: str, x: str, metrics) -> dict:
        f = job.progress_file
        if not f.exists():
            return {}
        rows = list(csv.DictReader(open(f)))
        if not rows:
            return {"updated": f.stat().st_mtime}
        last = rows[-1]
        done = float(last[x])
        out = {"done": done, "total": job.total, "updated": f.stat().st_mtime,
               "metrics": {k: _num(last.get(c)) for k, c in metrics}}
        if job.total:
            out["pct"] = min(100.0, 100.0 * done / job.total)
            if status == "finished" and done < job.total:  # e.g. PILCO --stop-at-success
                out["pct"], out["early"] = 100.0, True
            wall = _num(last.get("wall_s"))
            if status == "running" and wall and done > 0 and done < job.total:
                out["eta_s"] = wall / done * (job.total - done)
        step = max(1, len(rows) // 150)
        sel = rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else [])
        out["history"] = {"x": [_num(r[x]) for r in sel],
                          "success": [_num(r.get("success_rate")) for r in sel]}
        return out

    def _progress_robustness(self, job: Job) -> dict:
        log = self.log_path(job)
        if not log.exists():
            return {}
        text = log.read_text(errors="replace")
        text = text[text.rfind("=== "):]  # current run only
        total = sum(len(re.findall(r"\d+", m)) for m in re.findall(r"seeds \[([^\]]*)\]", text))
        done = len(re.findall(r"^\s+done ", text, flags=re.M))
        out = {"done": done, "total": total or None, "updated": log.stat().st_mtime, "metrics": {}}
        if total:
            out["pct"] = 100.0 * done / total
        return out

    # ------------------------------------------------------------ snapshots
    def snapshot(self) -> dict:
        procs = _proc_table()
        managed_pgids = {st["pgid"] for st in self._load().values()}
        groups = []
        for g in self.groups:
            jobs = []
            for j in g.jobs:
                s = self.status(j, procs)
                jobs.append({"id": j.id, "label": j.label, "kind": j.kind, "status": s,
                             "can": self.can(j, s), "progress": self.progress(j, s),
                             "has_results": j.progress_file.exists() or self.log_path(j).exists(),
                             "resumable": j.resumable, "total": j.total})
            groups.append({"name": g.name, "description": g.description, "jobs": jobs})
        return {"time": time.time(), "system": system_stats(), "groups": groups,
                "external": external_processes(procs, managed_pgids, self.python)}

    def log_tail(self, job_id: str, n: int = 200) -> str:
        p = self.log_path(self.jobs[job_id])
        if not p.exists():
            return ""
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 64_000))
            lines = f.read().decode(errors="replace").splitlines()
        return "\n".join(lines[-n:])


def _num(v):
    try:
        x = float(v)
        return None if x != x else x  # NaN -> None (JSON-safe)
    except (TypeError, ValueError):
        return None


def system_stats() -> dict:
    load1, load5, _ = os.getloadavg()
    mem = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            mem[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    du = shutil.disk_usage(ROOT)
    return {"load1": load1, "load5": load5, "cpus": os.cpu_count(),
            "mem_total": mem.get("MemTotal"), "mem_avail": mem.get("MemAvailable"),
            "disk_total": du.total, "disk_free": du.free}


def external_processes(procs: dict, managed_pgids: set, python: Path) -> list[dict]:
    """Project training/eval scripts running outside the dashboard (e.g. started by hand)."""
    out = []
    for pid, p in procs.items():
        if p["pgrp"] in managed_pgids or "scripts/" not in p["cmd"]:
            continue
        if str(python) not in p["cmd"] and not p["cmd"].startswith(str(ROOT)):
            continue
        out.append({"pid": pid, "state": p["state"], "cmd": p["cmd"].replace(str(ROOT) + "/", "")[:160]})
    return sorted(out, key=lambda r: r["pid"])


def signal_external(pid: int, action: str, python: Path = PYTHON) -> None:
    """Pause/continue/stop an external project process (verified to be ours first)."""
    procs = _proc_table()
    p = procs.get(pid)
    if not p or "scripts/" not in p["cmd"] or str(python) not in p["cmd"]:
        raise RuntimeError(f"pid {pid} is not a project script")
    sig = {"pause": signal.SIGSTOP, "continue": signal.SIGCONT, "stop": signal.SIGTERM}[action]
    os.kill(pid, sig)
    if action == "stop":
        try:
            os.kill(pid, signal.SIGCONT)  # let a paused process handle SIGTERM
        except ProcessLookupError:
            pass
