"""Tests for scripts/make_tables.py on synthetic results directories."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
mt = importlib.util.module_from_spec(_spec)
sys.modules["make_tables"] = mt
_spec.loader.exec_module(mt)

SAC_COLS = ["step", "env_seconds", "episodes", "success_rate", "ttb_mean", "mean_return", "std_return",
            "violation_rate"]
PILCO_COLS = ["iteration", "rollouts", "interaction_s", "success_rate", "ttb_mean", "mean_return",
              "violation_rate"]


def _write(path: Path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)


def sac_run(root: Path, tag: str, seed: int, success: list[float], total_steps: int | None = None,
            every: int = 5000, ttb: float = 1.0, stale: bool = True, dirname: str | None = None):
    d = root / "sac" / tag / (dirname or f"seed{seed}")
    rows = []
    for i, s in enumerate(success, start=1):
        step = i * every
        rows.append([step, step * 0.02, i, s, ttb if s > 0 else "nan", 0.0, 0.0, 0.0])
    _write(d / "progress.csv", SAC_COLS, rows)
    total = total_steps if total_steps is not None else every * len(success)
    (d / "config.json").write_text(json.dumps({"args": {"total_steps": total}, "dt": 0.02}))
    if stale:
        old = time.time() - 24 * 3600
        os.utime(d / "progress.csv", (old, old))
    return d


def pilco_run(root: Path, task: str, seed: int, rows, iters: int, stop=None):
    d = root / "pilco" / task / f"seed{seed}"
    _write(d / "progress.csv", PILCO_COLS,
           [[i, i + 1, sec, s, ttb, 0.0, 0.0] for i, (sec, s, ttb) in enumerate(rows, start=1)])
    (d / "config.json").write_text(json.dumps({"iters": iters, "stop_at_success": stop}))
    return d


def robustness_summary(root: Path):
    cols = ["method", "mass_scale", "length_scale", "friction_scale", "delay", "sweep", "n_seeds", "seeds",
            "n_episodes_total", "success_rate_mean", "success_rate_std", "ttb_mean_mean", "ttb_mean_std",
            "ttb_n_seeds"]
    rows = [
        ["lqr", 1.0, 1.0, 1.0, 0.0, "nominal", 1, "0", 20, 1.0, 0.0, 3.1, 0.0, 1],
        ["lqr", 1.0, 0.7, 1.0, 0.0, "length", 1, "0", 20, 1.0, 0.0, 2.4, 0.0, 1],
        ["sac", 1.0, 1.0, 1.0, 0.0, "nominal", 2, "0 1", 40, 0.5, 0.5, 1.0, 0.0, 1],
        ["sac", 1.0, 0.7, 1.0, 0.0, "length", 2, "0 1", 40, 0.0, 0.0, "nan", "nan", 0],
    ]
    _write(root / "robustness" / "summary.csv", cols, rows)


def build(tmp_path: Path):
    return mt.build(tmp_path / "results", tmp_path / "paper", tmp_path / "csv", 0.9, verbose=False)


def row(res, method):
    return next(r for r in res["main"] if r["method"] == method)


# --------------------------------------------------------------------------- tests
def test_sac_aggregation_and_seconds_conversion(tmp_path):
    root = tmp_path / "results"
    # seed0 reaches 0.9 at 10k steps (200 s), seed1 at 20k (400 s), seed2 never
    sac_run(root, "furuta", 0, [0.0, 0.95, 1.0, 1.0])
    sac_run(root, "furuta", 1, [0.0, 0.5, 0.8, 0.9])
    sac_run(root, "furuta", 2, [0.0, 0.0, 0.3, 0.2])
    res = build(tmp_path)
    r = row(res, "sac")
    assert r["n_seeds"] == 3 and r["n_reached"] == 2 and r["n_running"] == 0
    assert r["steps_to_thr_mean"] == pytest.approx(15000.0)
    assert r["steps_to_thr_std"] == pytest.approx(5000.0)  # population std
    assert r["steps_to_thr_n"] == 2
    assert r["seconds_to_thr_mean"] == pytest.approx(15000 * 0.02)
    assert r["final_success_mean"] == pytest.approx((1.0 + 0.9 + 0.2) / 3)
    assert r["best_success_mean"] == pytest.approx((1.0 + 0.9 + 0.3) / 3)
    assert r["budget"] == 20000
    # threshold is inclusive (0.9 counts) and per-seed rows are exported
    s1 = next(s for s in res["per_seed"] if s["method"] == "sac" and s["seed"] == 1)
    assert s1["steps_to_thr"] == 20000 and s1["seconds_to_thr"] == pytest.approx(400.0)
    assert (tmp_path / "csv" / "per_seed.csv").is_file()


def test_ignores_archived_dirs_and_handles_missing(tmp_path):
    root = tmp_path / "results"
    sac_run(root, "furuta", 0, [1.0])
    sac_run(root, "furuta", 0, [0.0], dirname="seed0_300k")  # archived: ignored
    (root / "sac" / "furuta_dr" / "seed0").mkdir(parents=True)  # no progress.csv at all
    res = build(tmp_path)
    assert row(res, "sac")["n_seeds"] == 1
    assert row(res, "sac")["final_success_mean"] == 1.0
    dr = row(res, "sac_dr")
    assert dr["n_seeds"] == 0 and dr["final_success_n"] == 0
    # everything missing renders as a dash with the seed count
    md = res["main_md"]
    line = next(l for l in md.splitlines() if l.startswith("| SAC + DR |"))
    assert mt.DASH in line
    tex = (tmp_path / "paper" / "tables" / "main_results.tex").read_text()
    assert "\\toprule" in tex and "\\bottomrule" in tex and "---" in tex
    assert "nan" not in tex.lower()
    # absent pilots are dropped; robustness table degrades gracefully with no summary.csv
    assert all(r["method"] != "sac_vp03" for r in res["main"])
    assert "no robustness" in (tmp_path / "paper" / "tables" / "robustness.tex").read_text()


def test_running_seeds_counted_but_not_aggregated(tmp_path):
    root = tmp_path / "results"
    sac_run(root, "furuta_dr_vp01", 0, [0.5, 1.0], total_steps=10000)
    sac_run(root, "furuta_dr_vp01", 1, [0.0], total_steps=10000, stale=False)  # in progress
    sac_run(root, "furuta_dr_vp01", 2, [0.0, 0.0], total_steps=1_000_000)  # stale + incomplete: stopped
    res = build(tmp_path)
    r = row(res, "sac_dr_vp01")
    assert r["n_running"] == 1 and r["n_seeds"] == 2 and r["n_stopped"] == 1
    assert r["final_success_mean"] == pytest.approx(0.5)
    stopped = next(s for s in res["per_seed"] if s["method"] == "sac_dr_vp01" and s["seed"] == 2)
    assert stopped["status"] == "stopped" and stopped["budget"] == 10000  # budget = what it used
    assert "running" in mt.fmt_seeds(r)


def test_pilco_seconds_and_steps(tmp_path):
    root = tmp_path / "results"
    # stopped at success after 2 iterations; interaction_s is used directly
    pilco_run(root, "stabilize", 0, [(6.0, 0.0, math.nan), (9.0, 1.0, 0.0)], iters=8, stop=1.0)
    pilco_run(root, "stabilize", 1, [(4.0, 0.5, 0.0), (8.0, 0.95, 0.0), (12.0, 1.0, 0.0)], iters=3)
    pilco_run(root, "swingup_r3", 0, [(7.3, 0.0, math.nan)], iters=1)
    res = build(tmp_path)
    r = row(res, "pilco_stabilize")
    assert r["n_seeds"] == 2 and r["n_reached"] == 2
    assert r["seconds_to_thr_mean"] == pytest.approx((9.0 + 8.0) / 2)
    assert r["steps_to_thr_mean"] == pytest.approx((90 + 80) / 2)  # 0.1 s PILCO steps
    sw = row(res, "pilco_swingup")
    assert sw["n_seeds"] == 1 and sw["n_reached"] == 0 and sw["seconds_to_thr_n"] == 0
    assert sw["final_ttb_n"] == 0


def test_lqr_and_robustness_from_summary(tmp_path):
    root = tmp_path / "results"
    robustness_summary(root)
    sac_run(root, "furuta", 0, [1.0])
    res = build(tmp_path)
    lqr = row(res, "lqr")
    assert lqr["final_success_mean"] == 1.0 and lqr["final_ttb_mean"] == pytest.approx(3.1)
    rob = {(x["method"], x["config"]): x for x in res["robustness"]}
    assert rob[("sac", "length x0.7")]["success_mean"] == 0.0
    assert rob[("sac", "nominal")]["success_std"] == 0.5
    assert rob[("lqr", "mass x0.7")]["n_seeds"] == 0  # missing config
    tex = (tmp_path / "paper" / "tables" / "robustness.tex").read_text()
    assert "0.50 $\\pm$ 0.50" in tex and "---" in tex
    nums = (tmp_path / "paper" / "tables" / "numbers.tex").read_text()
    assert "\\newcommand{\\robSacLengthLow}{0.00 $\\pm$ 0.00}" in nums
    assert "\\newcommand{\\robLqrNominal}{1.00}" in nums
    assert "\\newcommand{\\robPilcoNominal}{---}" in nums  # absent method still defined
    assert "\\newcommand{\\resSacSec}{---}" in nums or "\\resSacSec" in nums


def test_formatting():
    assert mt.fmt_pm(float("nan"), float("nan"), 0) == mt.DASH
    assert mt.fmt_pm(0.8, 0.4, 5) == "0.80 ± 0.40"
    assert mt.fmt_pm(0.8, 0.0, 1) == "0.80"
    assert mt.fmt_pm(237500, 32900, 4, 1, kilo=True) == "237.5k ± 32.9k"
    assert mt.fmt_pm(0.8, 0.4, 5, tex=True) == "0.80 $\\pm$ 0.40"


def test_rerun_is_idempotent(tmp_path):
    root = tmp_path / "results"
    sac_run(root, "furuta", 0, [0.0, 1.0])
    build(tmp_path)
    a = (tmp_path / "paper" / "tables" / "numbers.tex").read_text()
    build(tmp_path)
    assert (tmp_path / "paper" / "tables" / "numbers.tex").read_text() == a
