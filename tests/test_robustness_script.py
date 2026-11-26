"""Tests for scripts/robustness_eval.py (fast: tiny fake checkpoints, 1-episode runs)."""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from furuta.agents.sac import SACAgent, SACConfig
from furuta.sim.params import FurutaParams

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("robustness_eval", ROOT / "scripts" / "robustness_eval.py")
re_mod = importlib.util.module_from_spec(_spec)
sys.modules["robustness_eval"] = re_mod  # so Pool workers (fork) can unpickle its functions
_spec.loader.exec_module(re_mod)

ROW_COLS = {"method", "seed", "checkpoint", "mass_scale", "length_scale", "friction_scale", "delay",
            "sweep", "n_episodes", "success_rate", "n_success", "ttb_mean", "ttb_std", "mean_return",
            "std_return", "violation_rate", "mean_length", "max_abs_theta"}
SUMMARY_COLS = {"method", "mass_scale", "length_scale", "friction_scale", "delay", "sweep", "n_seeds",
                "seeds", "n_episodes_total", "success_rate_mean", "success_rate_std", "ttb_mean_mean",
                "ttb_mean_std", "ttb_n_seeds", "violation_rate_mean", "violation_rate_std"}
TINY_GRID = ["--mass-scales", "1.0", "1.3", "--length-scales", "1.0", "--friction-scales", "1.0",
             "--delays", "0.0"]


def save_tiny_sac(path: Path, seed: int = 0) -> None:
    torch.manual_seed(seed)
    SACAgent(5, 1, SACConfig(hidden=(8, 8))).save(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- configs
def test_config_enumeration_counts():
    args = re_mod.parse_args([])
    base = FurutaParams()
    assert len(re_mod.robustness_configs(base, **re_mod.grid_from_args(args))) == 9
    args = re_mod.parse_args(["--full-factorial"])
    assert len(re_mod.robustness_configs(base, **re_mod.grid_from_args(args))) == 81
    args = re_mod.parse_args(TINY_GRID)
    assert len(re_mod.robustness_configs(base, **re_mod.grid_from_args(args))) == 2


# --------------------------------------------------------------------------- discovery
def make_results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    tag = root / "sac" / "furuta"
    for d in ("seed0", "seed2", "seed1", "seed0_300k", "seed3"):
        (tag / d).mkdir(parents=True)
    save_tiny_sac(tag / "seed0" / "best.pt", 0)
    save_tiny_sac(tag / "seed0" / "final.pt", 0)
    save_tiny_sac(tag / "seed2" / "best.pt", 2)  # no final.pt
    save_tiny_sac(tag / "seed0_300k" / "best.pt", 9)  # archived -> ignored
    save_tiny_sac(tag / "seed0_300k" / "final.pt", 9)
    (tag / "seed3" / "best.pt.tmp").write_text("")  # seed3: no checkpoint
    return root


def test_seed_discovery_ignores_archived_and_missing(tmp_path):
    root = make_results(tmp_path)
    tag = root / "sac" / "furuta"
    with pytest.warns(UserWarning) as rec:
        best = re_mod.discover_seed_checkpoints(tag, "best")
    assert sorted(Path(str(w.message).split(":")[0]).name for w in rec) == ["seed1", "seed3"]
    assert [(s, p.parent.name, p.name) for s, p in best] == [(0, "seed0", "best.pt"), (2, "seed2", "best.pt")]
    with pytest.warns(UserWarning) as rec:
        final = re_mod.discover_seed_checkpoints(tag, "final")
    assert sorted(Path(str(w.message).split(":")[0]).name for w in rec) == ["seed1", "seed2", "seed3"]
    assert [s for s, _ in final] == [0]
    assert re_mod.discover_seed_checkpoints(root / "sac" / "nope") == []


def test_discover_jobs_default_skips_missing_methods(tmp_path):
    root = make_results(tmp_path)
    with pytest.warns(UserWarning):
        jobs = re_mod.discover_jobs(list(re_mod.METHODS), root, "best")
    assert [(m, s) for m, s, _ in jobs] == [("lqr", 0), ("sac", 0), ("sac", 2)]
    assert jobs[0][2] is None
    # a loaded tiny agent acts in [-1, 1]
    pol = re_mod.load_policy("sac", jobs[1][2], FurutaParams())
    a = pol.act(np.zeros(5, np.float32), deterministic=True)
    assert a.shape == (1,) and abs(float(a[0])) <= 1.0


def test_pilco_stub_loader(tmp_path):
    from furuta.agents.pilco import RBFPolicy

    root = tmp_path / "results"
    kw = {"n_basis": 4, "umax": 1.0, "seed": 1}
    for d in ("seed0", "seed0_old"):
        (root / "pilco" / "swingup_r3" / d).mkdir(parents=True)
        torch.save({"policy_state": RBFPolicy(**kw).state_dict(), "policy_kwargs": kw},
                   root / "pilco" / "swingup_r3" / d / "policy.pt")
    found = re_mod.discover_pilco(root)
    assert [(s, p.parent.name) for s, p in found] == [(0, "seed0")]
    ctrl = re_mod.load_pilco(found[0][1])
    a = ctrl.act(np.array([0.0, 0.0, -1.0, 0.0, 0.0], np.float32))
    assert a.shape == (1,) and abs(float(a[0])) <= 1.0


# --------------------------------------------------------------------------- aggregation
def _row(method, seed, succ, ttb, viol, mass=1.0):
    return {"method": method, "seed": seed, "mass_scale": mass, "length_scale": 1.0,
            "friction_scale": 1.0, "delay": 0.0, "sweep": "nominal" if mass == 1.0 else "mass",
            "n_episodes": 10, "success_rate": succ, "ttb_mean": ttb, "violation_rate": viol,
            "mean_return": 100.0 * succ, "mean_length": 500.0}


def test_aggregation_across_seeds():
    rows = [_row("sac", 0, 0.5, 2.0, 0.2), _row("sac", 1, 1.0, float("nan"), 0.0),
            _row("sac", 2, 0.0, 4.0, 0.4), _row("sac", 0, 1.0, 1.0, 0.0, mass=1.3),
            _row("lqr", 0, 0.9, 3.0, 0.1)]
    summ = re_mod.aggregate(rows)
    assert len(summ) == 3
    s = next(r for r in summ if r["method"] == "sac" and r["mass_scale"] == 1.0)
    assert s["n_seeds"] == 3 and s["seeds"] == "0 1 2" and s["n_episodes_total"] == 30
    assert s["success_rate_mean"] == pytest.approx(0.5)
    assert s["success_rate_std"] == pytest.approx(np.std([0.5, 1.0, 0.0]))  # population std
    assert s["ttb_mean_mean"] == pytest.approx(3.0) and s["ttb_n_seeds"] == 2  # NaN seed ignored
    assert s["ttb_mean_std"] == pytest.approx(1.0)
    assert s["violation_rate_mean"] == pytest.approx(0.2)
    lq = next(r for r in summ if r["method"] == "lqr")
    assert lq["success_rate_std"] == 0.0 and lq["n_seeds"] == 1
    x, m, sd = re_mod.factor_curve(summ, "sac", "mass")
    assert list(x) == [1.0, 1.3] and list(m) == pytest.approx([0.5, 1.0]) and sd[1] == 0.0
    assert re_mod.config_label(rows[3]) == "mass x1.30"
    assert "nominal" in re_mod.format_table(summ)


# --------------------------------------------------------------------------- end to end
def test_end_to_end_lqr(tmp_path):
    out = tmp_path / "out"
    summ = re_mod.main(["--methods", "lqr", "--episodes", "1", *TINY_GRID, "--workers", "1",
                        "--results-root", str(tmp_path / "empty"), "--out", str(out)])
    assert len(summ) == 2
    rows = read_csv(out / "rows.csv")
    summary = read_csv(out / "summary.csv")
    assert len(rows) == 2 and len(summary) == 2
    assert ROW_COLS <= set(rows[0]) and SUMMARY_COLS <= set(summary[0])
    assert [r["sweep"] for r in rows] == ["nominal", "mass"]
    assert all(r["method"] == "lqr" and r["n_episodes"] == "1" for r in rows)
    assert all(0.0 <= float(r["success_rate_mean"]) <= 1.0 for r in summary)
    assert (out / "robustness.png").stat().st_size > 1000


def test_end_to_end_parallel_lqr_and_sac(tmp_path):
    root = make_results(tmp_path)
    out = tmp_path / "out"
    with pytest.warns(UserWarning):
        re_mod.main(["--methods", "lqr", "sac", "--episodes", "1", *TINY_GRID, "--workers", "3",
                     "--results-root", str(root), "--out", str(out), "--no-plot"])
    rows = read_csv(out / "rows.csv")
    assert [(r["method"], r["seed"]) for r in rows] == [
        ("lqr", "0"), ("lqr", "0"), ("sac", "0"), ("sac", "0"), ("sac", "2"), ("sac", "2")]
    summary = read_csv(out / "summary.csv")
    sac = [r for r in summary if r["method"] == "sac"]
    assert len(sac) == 2 and all(r["n_seeds"] == "2" for r in sac)
    assert not (out / "robustness.png").exists()
    assert math.isfinite(float(sac[0]["mean_return_mean"]))
