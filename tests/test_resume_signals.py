"""Graceful stop (SIGTERM) and resume for the training scripts, as used by the dashboard."""

from __future__ import annotations

import csv
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _wait_for(path: Path, timeout: float = 60.0, min_lines: int = 0):
    t0 = time.time()
    while not path.exists() or (min_lines and len(path.read_text().splitlines()) < min_lines):
        if time.time() - t0 > timeout:
            raise TimeoutError(path)
        time.sleep(0.2)


def test_sac_sigterm_saves_resume_and_resume_continues(tmp_path):
    common = ["--start-steps", "100", "--update-after", "100", "--eval-every", "200",
              "--eval-episodes", "1", "--hidden", "16", "16", "--checkpoint-every", "100000",
              "--out", str(tmp_path)]
    p = subprocess.Popen([PY, "scripts/train_sac.py", "--total-steps", "100000", *common], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _wait_for(tmp_path / "progress.csv", min_lines=2)  # header + first eval (step 200)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 143, out
    assert "resume.pt saved" in out
    ck = torch.load(tmp_path / "resume.pt", weights_only=False)
    stopped_at = ck["step"]
    assert 200 <= stopped_at < 100_000

    # Resume and run to a small total just past the stop point.
    target = (stopped_at // 200 + 2) * 200
    r = subprocess.run([PY, "scripts/train_sac.py", "--total-steps", str(target), "--resume", *common],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "resumed from" in r.stdout
    steps = [int(row["step"]) for row in csv.DictReader(open(tmp_path / "progress.csv"))]
    assert steps == sorted(steps) and steps[-1] == target


def test_pilco_resume_extends_run(tmp_path):
    common = ["--task", "stabilize", "--horizon", "5", "--n-basis", "5", "--gp-iters", "20",
              "--policy-iters", "3", "--eval-episodes", "1", "--threads", "1", "--out", str(tmp_path)]
    r1 = subprocess.run([PY, "scripts/train_pilco.py", "--iters", "1", *common], cwd=ROOT,
                        capture_output=True, text=True, timeout=300)
    assert r1.returncode == 0, r1.stdout + r1.stderr
    ck = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert ck["iteration"] == 1
    n1 = ck["n_transitions"]

    r2 = subprocess.run([PY, "scripts/train_pilco.py", "--iters", "2", "--resume", *common], cwd=ROOT,
                        capture_output=True, text=True, timeout=300)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "resumed from" in r2.stdout
    ck2 = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert ck2["iteration"] == 2 and ck2["n_transitions"] > n1
    its = [int(row["iteration"]) for row in csv.DictReader(open(tmp_path / "progress.csv"))]
    assert its == [1, 2]


def test_pilco_sigterm_exits_143(tmp_path):
    common = ["--task", "stabilize", "--horizon", "5", "--n-basis", "5", "--gp-iters", "20",
              "--policy-iters", "3", "--eval-episodes", "1", "--threads", "1", "--out", str(tmp_path)]
    p = subprocess.Popen([PY, "scripts/train_pilco.py", "--iters", "50", *common], cwd=ROOT,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _wait_for(tmp_path / "resume.pt", timeout=120)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 143, out
