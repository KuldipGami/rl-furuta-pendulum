"""Build the paper's results tables from everything on disk under results/.

    uv run python scripts/make_tables.py                  # write tables + print markdown
    uv run python scripts/make_tables.py --threshold 0.9 --results-root results

Re-runnable at any time: missing or still-running runs are handled gracefully
(cells show "—", the number of seeds n behind every aggregate is reported, and
seeds that are still training are counted separately and excluded from the
aggregates).

Inputs (relative to --results-root, default results/):
    sac/<tag>/seed<N>/progress.csv    one row per evaluation (20 nominal episodes)
    sac/<tag>/seed<N>/config.json     planned budget (args.total_steps), dt
    pilco/<task>/seed<N>/progress.csv one row per PILCO iteration (interaction_s)
    pilco/<task>/seed<N>/config.json  planned iterations / stop_at_success
    robustness/summary.csv            from scripts/robustness_eval.py
Only directories named exactly ``seed<N>`` count (archived ``seed0_300k`` etc.
are ignored).

Per seed we compute: final success (last evaluation), best success (best
evaluation = the checkpoint kept as best.pt / policy.pt), time to balance at the
final evaluation, and learning efficiency = first interaction at which the
evaluation success rate is >= threshold, in environment steps and in seconds of
interaction.  SAC: steps are 50 Hz control steps, seconds = steps * dt (0.02 s).
PILCO: seconds = interaction_s (transitions actually collected, 0.1 s each),
steps = interaction_s / 0.1 (PILCO transitions; 1 PILCO step = 5 env steps).
Aggregates are mean ± population std (ddof=0) over finished seeds (complete, or
stopped early = incomplete and not updated for RUNNING_HOURS; a stopped run's budget
is what it used); learning
efficiency is aggregated over the seeds that reached the threshold.
The energy+LQR baseline is deterministic and has no training; its numbers come
from the nominal row of robustness/summary.csv.

Outputs:
    paper/tables/main_results.tex   booktabs tabular (main comparison)
    paper/tables/robustness.tex     booktabs tabular (success under perturbations)
    paper/tables/numbers.tex        \\newcommand macros for every number cited in the text
    results/tables/main_results.csv, per_seed.csv, robustness.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED_DIR_RE = re.compile(r"^seed(\d+)$")
SAC_DT = 0.02  # 50 Hz control
PILCO_DT = 0.1  # PILCO control interval (ActionRepeat 5)
DASH = "—"

# (method key, results subdir, label, macro stem, group)
SAC_METHODS = [
    ("sac", "furuta", "SAC (no DR)", "Sac", "main"),
    ("sac_vp01", "furuta_vp01_nodr", "SAC + vel. pen. (no DR)", "SacVp", "main"),
    ("sac_dr", "furuta_dr", "SAC + DR", "SacDr", "main"),
    ("sac_dr_vp01", "furuta_dr_vp01", "SAC + DR + vel. pen.", "SacDrVp", "main"),
    ("sac_1m", "furuta_1m", "SAC (no DR), 1M steps", "SacOneM", "extra"),
    ("sac_dr_vp005", "furuta_dr_vp005", "SAC + DR + vel. pen. 0.005", "SacDrVpLow", "extra"),
    ("sac_dr_vp02", "furuta_dr_vp02", "SAC + DR + vel. pen. 0.02", "SacDrVpHigh", "extra"),
    ("sac_vp01_pilot", "furuta_vp01", "SAC + vel. pen. 0.01 (pilot)", "SacVpPilot", "pilot"),
    ("sac_vp03_pilot", "furuta_vp03", "SAC + vel. pen. 0.03 (pilot)", "SacVpThreePilot", "pilot"),
]
PILCO_METHODS = [
    ("pilco_swingup", "swingup_r3", "PILCO (swing-up, restarts)", "PilcoSwing", "main"),
    ("pilco_stabilize", "stabilize", "PILCO (stabilize only)", "PilcoStab", "main"),
    ("pilco_swingup_norestart", "swingup", "PILCO (swing-up, no restarts)", "PilcoSwingNoRestart", "extra"),
]
LQR = ("lqr", "Energy + LQR", "Lqr")
METHOD_ORDER = ["lqr", "sac", "sac_vp01", "sac_dr", "sac_dr_vp01", "pilco_swingup", "pilco_stabilize",
                "sac_1m", "sac_dr_vp005", "sac_dr_vp02", "pilco_swingup_norestart", "sac_vp01_pilot", "sac_vp03_pilot"]
# robustness_eval.py method names -> label / macro stem
ROB_METHODS = {
    "lqr": ("Energy + LQR", "Lqr"),
    "sac": ("SAC (no DR)", "Sac"),
    "sac_vp01": ("SAC + v.p. (no DR)", "SacVp"),
    "sac_dr": ("SAC + DR", "SacDr"),
    "sac_dr_vp01": ("SAC + DR + v.p.", "SacDrVp"),
    "pilco": ("PILCO", "Pilco"),
}
ROB_ORDER = ["lqr", "sac", "sac_vp01", "sac_dr", "sac_dr_vp01", "pilco"]
# one-factor-at-a-time configs: (sweep, key, value) -> (tex label, md label, macro suffix)
ROB_CONFIGS = [
    ("nominal", None, None, "nominal", "nominal", "Nominal"),
    ("mass", "mass_scale", 0.7, r"mass $\times 0.7$", "mass x0.7", "MassLow"),
    ("mass", "mass_scale", 1.3, r"mass $\times 1.3$", "mass x1.3", "MassHigh"),
    ("length", "length_scale", 0.7, r"length $\times 0.7$", "length x0.7", "LengthLow"),
    ("length", "length_scale", 1.3, r"length $\times 1.3$", "length x1.3", "LengthHigh"),
    ("friction", "friction_scale", 0.7, r"friction $\times 0.7$", "friction x0.7", "FrictionLow"),
    ("friction", "friction_scale", 1.3, r"friction $\times 1.3$", "friction x1.3", "FrictionHigh"),
    ("delay", "delay", 0.01, "delay 10 ms", "delay 10 ms", "DelayTen"),
    ("delay", "delay", 0.02, "delay 20 ms", "delay 20 ms", "DelayTwenty"),
]


# --------------------------------------------------------------------------- helpers
def fnum(x) -> float:
    """Parse a CSV cell to float (empty / unparsable -> NaN)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def seed_dirs(parent: Path) -> list[tuple[int, Path]]:
    if not parent.is_dir():
        return []
    out = []
    for d in parent.iterdir():
        m = SEED_DIR_RE.match(d.name)
        if d.is_dir() and m:
            out.append((int(m.group(1)), d))
    return sorted(out)


def mean_std(values) -> tuple[float, float, int]:
    """(mean, population std, n) over finite values; (nan, nan, 0) if none."""
    v = np.asarray([x for x in values if x is not None], dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std()), int(v.size)


def first_reach(xs, rates, threshold) -> float:
    for x, r in zip(xs, rates):
        if np.isfinite(r) and r >= threshold - 1e-9:
            return float(x)
    return float("nan")


# --------------------------------------------------------------------------- per-seed loading
@dataclass
class SeedRun:
    method: str
    seed: int
    status: str  # "complete" | "running" (recently updated) | "stopped" (incomplete, stale)
    budget: float  # steps (SAC) / iterations (PILCO) actually used; planned budget if complete
    last_x: float  # last logged step / iteration
    steps: list = field(default_factory=list)  # env steps at each eval
    seconds: list = field(default_factory=list)  # interaction seconds at each eval
    success: list = field(default_factory=list)
    ttb: list = field(default_factory=list)


RUNNING_HOURS = 3.0  # an incomplete run whose progress.csv changed more recently counts as running


def _status(complete: bool, progress: Path, budget: float, last: float) -> tuple[str, float]:
    """(status, effective budget). Stale incomplete runs were stopped: their budget is what they used."""
    if complete:
        return "complete", budget if np.isfinite(budget) else last
    age_h = (time.time() - progress.stat().st_mtime) / 3600.0
    if age_h < RUNNING_HOURS:
        return "running", budget
    return "stopped", last


def load_sac_seed(method: str, seed: int, d: Path) -> SeedRun | None:
    rows = read_csv(d / "progress.csv")
    if not rows:
        return None
    cfg = read_json(d / "config.json")
    cfg_r = read_json(d / "config_resume.json")  # a resumed/extended run overrides the budget
    args = (cfg_r or cfg).get("args", {})
    dt = fnum((cfg_r or cfg).get("dt", SAC_DT))
    dt = dt if np.isfinite(dt) and dt > 0 else SAC_DT
    steps = [fnum(r.get("step")) for r in rows]
    budget = fnum(args.get("total_steps"))
    last = steps[-1]
    if np.isfinite(budget):
        complete = last >= budget
    else:
        complete = (d / "final.pt").is_file()
    status, budget = _status(complete, d / "progress.csv", budget, last)
    return SeedRun(method, seed, status, budget, last, steps,
                   [s * dt for s in steps],
                   [fnum(r.get("success_rate")) for r in rows],
                   [fnum(r.get("ttb_mean")) for r in rows])


def load_pilco_seed(method: str, seed: int, d: Path) -> SeedRun | None:
    rows = read_csv(d / "progress.csv")
    if not rows:
        return None
    cfg = read_json(d / "config.json")
    its = [fnum(r.get("iteration")) for r in rows]
    secs = [fnum(r.get("interaction_s")) for r in rows]
    succ = [fnum(r.get("success_rate")) for r in rows]
    budget = fnum(cfg.get("iters"))
    stop = cfg.get("stop_at_success")
    stopped = stop is not None and np.isfinite(succ[-1]) and succ[-1] >= float(stop) - 1e-9
    complete = stopped or (np.isfinite(budget) and its[-1] >= budget)
    status, budget = _status(complete, d / "progress.csv", its[-1] if stopped else budget, its[-1])
    return SeedRun(method, seed, status, budget, its[-1],
                   [s / PILCO_DT for s in secs], secs, succ,
                   [fnum(r.get("ttb_mean")) for r in rows])


def seed_summary(run: SeedRun, threshold: float) -> dict:
    succ = np.asarray(run.success, dtype=float)
    finite = np.isfinite(succ)
    best_i = int(np.nanargmax(succ)) if finite.any() else -1
    steps90 = first_reach(run.steps, run.success, threshold)
    secs90 = first_reach(run.seconds, run.success, threshold)
    # stability: fraction of evaluations at/after the first threshold crossing that stay >= threshold
    stab = float("nan")
    if np.isfinite(steps90):
        k = run.steps.index(steps90)
        tail = succ[k:]
        tail = tail[np.isfinite(tail)]
        stab = float(np.mean(tail >= threshold - 1e-9)) if tail.size else float("nan")
    return {
        "method": run.method,
        "seed": run.seed,
        "status": run.status,
        "budget": run.budget,
        "last_x": run.last_x,
        "final_success": float(succ[-1]),
        "best_success": float(succ[best_i]) if best_i >= 0 else float("nan"),
        "final_ttb": float(run.ttb[-1]),
        "best_ttb": float(run.ttb[best_i]) if best_i >= 0 else float("nan"),
        "reached": int(np.isfinite(steps90)),
        "steps_to_thr": steps90,
        "seconds_to_thr": secs90,
        "stability_after_thr": stab,
        "total_seconds": float(run.seconds[-1]),
    }


# --------------------------------------------------------------------------- aggregation
AGG_KEYS = ("final_success", "best_success", "final_ttb", "best_ttb", "steps_to_thr",
            "seconds_to_thr", "stability_after_thr", "total_seconds")


def aggregate(method: str, label: str, seeds: list[dict], kind: str) -> dict:
    """Aggregate finished (complete or stopped) seeds; running seeds are only counted."""
    done = [s for s in seeds if s["status"] != "running"]
    out = {"method": method, "label": label, "kind": kind,
           "n_seeds": len(done), "n_running": len(seeds) - len(done),
           "n_stopped": sum(s["status"] == "stopped" for s in done),
           "n_reached": sum(s["reached"] for s in done),
           "seeds": " ".join(str(s["seed"]) for s in done),
           "budget": float(np.nanmax([s["budget"] for s in done])) if done and any(
               np.isfinite(s["budget"]) for s in done) else float("nan")}
    for k in AGG_KEYS:
        m, sd, n = mean_std(s[k] for s in done)
        out[f"{k}_mean"], out[f"{k}_std"], out[f"{k}_n"] = m, sd, n
    return out


def lqr_row(rob: list[dict]) -> dict:
    out = {"method": "lqr", "label": LQR[1], "kind": "lqr", "n_seeds": 0, "n_running": 0, "n_stopped": 0,
           "n_reached": 0, "seeds": "", "budget": float("nan")}
    for k in AGG_KEYS:
        out[f"{k}_mean"], out[f"{k}_std"], out[f"{k}_n"] = float("nan"), float("nan"), 0
    nom = [r for r in rob if r.get("method") == "lqr" and r.get("sweep") == "nominal"]
    if nom:
        r = nom[0]
        sr, ttb = fnum(r.get("success_rate_mean")), fnum(r.get("ttb_mean_mean"))
        out["n_seeds"] = 1
        out["n_episodes"] = int(fnum(r.get("n_episodes_total"))) if np.isfinite(
            fnum(r.get("n_episodes_total"))) else 0
        for k, v in (("final_success", sr), ("best_success", sr), ("final_ttb", ttb), ("best_ttb", ttb)):
            out[f"{k}_mean"], out[f"{k}_std"], out[f"{k}_n"] = v, 0.0, int(np.isfinite(v))
    return out


def collect(results_root: Path, threshold: float) -> tuple[list[dict], list[dict], list[dict]]:
    """Returns (main rows, per-seed rows, robustness summary rows)."""
    per_seed: list[dict] = []
    main: list[dict] = []
    rob = read_csv(results_root / "robustness" / "summary.csv")
    main.append(lqr_row(rob))
    for method, sub, label, _, group in SAC_METHODS:
        seeds = []
        for seed, d in seed_dirs(results_root / "sac" / sub):
            run = load_sac_seed(method, seed, d)
            if run is not None:
                seeds.append(seed_summary(run, threshold))
        per_seed += seeds
        if group == "pilot" and not seeds:
            continue  # pilots are optional; main methods always get a (possibly empty) row
        main.append(aggregate(method, label, seeds, "sac"))
    for method, sub, label, _, _ in PILCO_METHODS:
        seeds = []
        for seed, d in seed_dirs(results_root / "pilco" / sub):
            run = load_pilco_seed(method, seed, d)
            if run is not None:
                seeds.append(seed_summary(run, threshold))
        per_seed += seeds
        main.append(aggregate(method, label, seeds, "pilco"))
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    main.sort(key=lambda r: order.get(r["method"], 99))
    return main, per_seed, rob


# --------------------------------------------------------------------------- formatting
def _num(x: float, digits: int, kilo: bool) -> str:
    if kilo:
        if abs(x) >= 1e6 - 0.5e3:
            return f"{x / 1e6:.{max(digits, 2)}g}M"
        if digits == 0:
            return f"{x / 1e3:.0f}k"
        return f"{x / 1e3:.{digits}f}k"
    return f"{x:.{digits}f}"


def fmt_pm(m: float, s: float, n: int, digits: int = 2, kilo: bool = False, tex: bool = False) -> str:
    """'m ± s' (n >= 2), 'm' (n == 1), '—' (n == 0)."""
    if n == 0 or not np.isfinite(m):
        return r"---" if tex else DASH
    if n == 1 or not np.isfinite(s):
        return _num(m, digits, kilo)
    pm = r" $\pm$ " if tex else " ± "
    return f"{_num(m, digits, kilo)}{pm}{_num(s, digits, kilo)}"


def fmt_budget(r: dict) -> str:
    b = r["budget"]
    if not np.isfinite(b):
        return DASH
    if r["kind"] == "pilco":
        return f"{int(b)} it."
    return _num(b, 0, True) + " steps"


def fmt_seeds(r: dict, tex: bool = False) -> str:
    if r["kind"] == "lqr":
        return "det." if r["n_seeds"] else (r"---" if tex else DASH)
    s = str(r["n_seeds"])
    if r["n_stopped"]:
        s += f" ({r['n_stopped']} stopped)" if r["n_stopped"] < r["n_seeds"] else " (stopped)"
    if r["n_running"]:
        s += f" (+{r['n_running']} running)"
    return s


def fmt_reached(r: dict) -> str:
    if r["kind"] == "lqr":
        return "n/a"
    return f"{r['n_reached']}/{r['n_seeds']}" if r["n_seeds"] else DASH


def main_cells(r: dict, tex: bool) -> list[str]:
    g = lambda k, d=2, kilo=False: fmt_pm(r[f"{k}_mean"], r[f"{k}_std"], r[f"{k}_n"], d, kilo, tex)  # noqa: E731
    lab = r["label"]
    steps_digits = 1
    if r["kind"] == "pilco":
        steps = fmt_pm(r["steps_to_thr_mean"], r["steps_to_thr_std"], r["steps_to_thr_n"], 0, False, tex)
    else:
        steps = g("steps_to_thr", steps_digits, True)
    secs = g("seconds_to_thr", 0 if r["kind"] != "pilco" else 1)
    if r["kind"] == "lqr":
        steps = secs = "n/a"
    budget = fmt_budget(r)
    if tex:
        lab = lab.replace("&", r"\&")
        budget = budget.replace(DASH, "---")
    return [lab, budget, fmt_seeds(r, tex), g("final_success"), g("best_success"), g("final_ttb"),
            fmt_reached(r).replace(DASH, "---" if tex else DASH), steps, secs]


MAIN_HEAD_MD = ["Method", "Budget", "Seeds", "Success (final)", "Success (best)", "TTB [s]",
                "Seeds ≥90%", "Steps to 90%", "Interaction to 90% [s]"]
MAIN_HEAD_TEX = ["Method", "Budget", "$n$", "Succ.\\ (final)", "Succ.\\ (best)", "TTB [s]",
                 "$\\geq$90\\,\\%", "Steps to 90\\,\\%", "Time to 90\\,\\% [s]"]


def markdown_table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def tex_tabular(head: list[str], rows: list[list[str]], align: str, midrule_before: set[int] = frozenset(),
                comment: str = "") -> str:
    out = [f"% generated by scripts/make_tables.py -- do not edit by hand{comment}",
           f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrule_before:
            out.append("\\midrule")
        out.append(" & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- robustness
def rob_lookup(rob: list[dict], method: str, sweep: str, key: str | None, value: float | None) -> dict | None:
    for r in rob:
        if r.get("method") != method or r.get("sweep") != sweep:
            continue
        if key is None or math.isclose(fnum(r.get(key)), value, abs_tol=1e-9):
            return r
    return None


def robustness_rows(rob: list[dict]) -> tuple[list[str], list[dict]]:
    methods = [m for m in ROB_ORDER if any(r.get("method") == m for r in rob)]
    methods += sorted({r["method"] for r in rob if r.get("method") not in ROB_ORDER})
    long = []
    for sweep, key, value, tex_lab, md_lab, suffix in ROB_CONFIGS:
        for m in methods:
            r = rob_lookup(rob, m, sweep, key, value)
            n = int(fnum(r.get("n_seeds"))) if r and np.isfinite(fnum(r.get("n_seeds"))) else 0
            long.append({
                "method": m, "config": md_lab, "tex_config": tex_lab, "suffix": suffix,
                "n_seeds": n, "seeds": r.get("seeds", "") if r else "",
                "success_mean": fnum(r.get("success_rate_mean")) if r else float("nan"),
                "success_std": fnum(r.get("success_rate_std")) if r else float("nan"),
                "ttb_mean": fnum(r.get("ttb_mean_mean")) if r else float("nan"),
                "ttb_std": fnum(r.get("ttb_mean_std")) if r else float("nan"),
                "ttb_n_seeds": int(fnum(r.get("ttb_n_seeds"))) if r and np.isfinite(
                    fnum(r.get("ttb_n_seeds"))) else 0,
            })
    return methods, long


def robustness_tables(rob: list[dict]) -> tuple[str, str, list[str], list[dict]]:
    methods, long = robustness_rows(rob)
    if not methods:
        return "_no robustness results_", "% no robustness results yet\n\\textit{(no robustness results)}\n", methods, long
    n_of = {m: max([x["n_seeds"] for x in long if x["method"] == m] or [0]) for m in methods}
    lab = lambda m: ROB_METHODS.get(m, (m, ""))[0]  # noqa: E731
    head_md = ["Config"] + [f"{lab(m)} (n={n_of[m]})" for m in methods]
    head_tex = ["Configuration"] + [f"\\shortstack{{{lab(m)}\\\\($n{{=}}{n_of[m]}$)}}" for m in methods]
    md_rows, tex_rows = [], []
    for sweep, key, value, tex_lab, md_lab, suffix in ROB_CONFIGS:
        cells = [x for x in long if x["config"] == md_lab]
        by_m = {x["method"]: x for x in cells}
        md, tx = [md_lab], [tex_lab]
        for m in methods:
            x = by_m[m]
            # n==1 (LQR, deterministic) -> plain value
            md.append(fmt_pm(x["success_mean"], x["success_std"], x["n_seeds"], 2))
            tx.append(fmt_pm(x["success_mean"], x["success_std"], x["n_seeds"], 2, tex=True))
        md_rows.append(md)
        tex_rows.append(tx)
    # mean over the 8 perturbed configs (per method)
    avg_md, avg_tx = ["mean (perturbed)"], ["mean over perturbations"]
    for m in methods:
        vals = [x["success_mean"] for x in long if x["method"] == m and x["suffix"] != "Nominal"]
        mu, _, n = mean_std(vals)
        avg_md.append(fmt_pm(mu, 0, min(n, 1), 2))
        avg_tx.append(fmt_pm(mu, 0, min(n, 1), 2, tex=True))
    md_rows.append(avg_md)
    tex_rows.append(avg_tx)
    md = markdown_table(head_md, md_rows)
    tex = tex_tabular(head_tex, tex_rows, "l" + "c" * len(methods),
                      midrule_before={1, len(tex_rows) - 1})
    return md, tex, methods, long


# --------------------------------------------------------------------------- macros
def _macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def number_macros(main: list[dict], rob_long: list[dict], rob_methods: list[str], threshold: float) -> str:
    stems = {m: s for m, _, _, s, _ in SAC_METHODS}
    stems.update({m: s for m, _, _, s, _ in PILCO_METHODS})
    stems["lqr"] = LQR[2]
    lines = ["% generated by scripts/make_tables.py -- do not edit by hand",
             "% \\res<Method><Quantity>: main results; \\rob<Method><Config>: robustness success rate",
             _macro("resThreshold", f"{threshold * 100:.0f}\\,\\%")]
    for r in main:
        st = stems.get(r["method"])
        if not st:
            continue
        g = lambda k, d=2, kilo=False: fmt_pm(r[f"{k}_mean"], r[f"{k}_std"], r[f"{k}_n"], d, kilo, True)  # noqa: E731
        is_pilco = r["kind"] == "pilco"
        vals = {
            "NSeeds": str(r["n_seeds"]),
            "NRunning": str(r["n_running"]),
            "Reached": f"{r['n_reached']}/{r['n_seeds']}" if r["n_seeds"] else "---",
            "Final": g("final_success"),
            "Best": g("best_success"),
            "TTB": g("final_ttb"),
            "BestTTB": g("best_ttb"),
            "Steps": (fmt_pm(r["steps_to_thr_mean"], r["steps_to_thr_std"], r["steps_to_thr_n"], 0, False, True)
                      if is_pilco else g("steps_to_thr", 1, True)),
            "Sec": g("seconds_to_thr", 1 if is_pilco else 0),
            "Stab": g("stability_after_thr"),
            "TotalSec": g("total_seconds", 1 if is_pilco else 0),
            "Budget": fmt_budget(r).replace(DASH, "---"),
        }
        for q, v in vals.items():
            lines.append(_macro(f"res{st}{q}", v))
    for m in rob_methods:
        st = ROB_METHODS.get(m, (m, None))[1]
        if not st:
            continue
        vals = [x for x in rob_long if x["method"] == m]
        for x in vals:
            lines.append(_macro(f"rob{st}{x['suffix']}",
                                fmt_pm(x["success_mean"], x["success_std"], x["n_seeds"], 2, tex=True)))
        pert = [x["success_mean"] for x in vals if x["suffix"] != "Nominal"]
        mu, _, n = mean_std(pert)
        lines.append(_macro(f"rob{st}Avg", fmt_pm(mu, 0, min(n, 1), 2, tex=True)))
        lines.append(_macro(f"rob{st}Min", fmt_pm(min(pert) if n else float("nan"), 0, min(n, 1), 2, tex=True)))
        lines.append(_macro(f"rob{st}N", str(max([x["n_seeds"] for x in vals] or [0]))))
    # robustness macros referenced by the paper must exist even if the method is absent
    present = {ROB_METHODS[m][1] for m in rob_methods if m in ROB_METHODS}
    for m, (_, st) in ROB_METHODS.items():
        if st in present:
            continue
        for *_, suffix in ROB_CONFIGS:
            lines.append(_macro(f"rob{st}{suffix}", "---"))
        for q in ("Avg", "Min"):
            lines.append(_macro(f"rob{st}{q}", "---"))
        lines.append(_macro(f"rob{st}N", "0"))
    # main-result macros for methods with no row at all (e.g. pilots absent)
    have = {stems[r["method"]] for r in main if r["method"] in stems}
    for st in set(stems.values()) - have:
        for q in ("NSeeds", "NRunning", "Reached", "Final", "Best", "TTB", "BestTTB", "Steps", "Sec",
                  "Stab", "TotalSec", "Budget"):
            lines.append(_macro(f"res{st}{q}", "---" if q not in ("NSeeds", "NRunning") else "0"))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CSV
def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- main
def robustness_full_table(results_root: Path):
    """Combined-perturbation sweep (robustness_eval.py --full-factorial) summarized per method."""
    f = results_root / "robustness_full" / "summary.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    out = []
    for m in ROB_ORDER + sorted({r["method"] for r in rows} - set(ROB_ORDER)):
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        sr = [float(r["success_rate_mean"]) for r in rs]
        off = [float(r["success_rate_mean"]) for r in rs if float(r["length_scale"]) != 1.0]
        out.append({"method": m, "label": ROB_METHODS.get(m, (m, m))[0], "stem": ROB_METHODS.get(m, (m, m))[1],
                    "n_configs": len(rs), "n_seeds": int(rs[0]["n_seeds"]), "mean": sum(sr) / len(sr),
                    "worst": min(sr), "n_below_half": sum(x < 0.5 for x in sr),
                    "mean_length_off": sum(off) / len(off) if off else float("nan")})
    head_md = ["Method", "Seeds", "Mean success", "Worst config", "Configs < 0.5", "Mean (length ≠ 1)"]
    head_tex = ["Method", "Seeds", "Mean", "Worst", "Configs $<0.5$", r"Mean (length $\neq 1$)"]
    cells = [[r["label"], str(r["n_seeds"]), f"{r['mean']:.2f}", f"{r['worst']:.2f}",
              f"{r['n_below_half']}/{r['n_configs']}", f"{r['mean_length_off']:.2f}"] for r in out]
    macros = [f"\\newcommand{{\\robFull{r['stem']}{k}}}{{{v}}}" for r in out for k, v in (
        ("Mean", f"{r['mean']:.2f}"), ("Worst", f"{r['worst']:.2f}"), ("Below", str(r["n_below_half"])),
        ("LenOff", f"{r['mean_length_off']:.2f}"))]
    macros.append(f"\\newcommand{{\\robFullNConfigs}}{{{out[0]['n_configs'] if out else 0}}}")
    return {"rows": out, "md": markdown_table(head_md, cells),
            "tex": tex_tabular(head_tex, cells, "lccccc"),
            "macros": "\n".join(macros) + "\n"}


def build(results_root: Path, paper_dir: Path, csv_dir: Path, threshold: float = 0.9,
          verbose: bool = True) -> dict:
    main, per_seed, rob = collect(results_root, threshold)
    md_rows = [main_cells(r, tex=False) for r in main]
    tex_rows = [main_cells(r, tex=True) for r in main]
    pilot_idx = [i for i, r in enumerate(main) if r["method"] in
                 ("sac_1m", "sac_dr_vp005", "sac_dr_vp02", "pilco_swingup_norestart", "sac_vp01_pilot", "sac_vp03_pilot")]
    pilco_idx = [i for i, r in enumerate(main) if r["kind"] == "pilco"]
    rules = {1}
    if pilco_idx:
        rules.add(pilco_idx[0])
    if pilot_idx:
        rules.add(pilot_idx[0])
    main_tex = tex_tabular(MAIN_HEAD_TEX, tex_rows, "lllcccccc", midrule_before=rules)
    main_md = markdown_table(MAIN_HEAD_MD, md_rows)
    rob_md, rob_tex, rob_methods, rob_long = robustness_tables(rob)
    macros = number_macros(main, rob_long, rob_methods, threshold)

    tdir = paper_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "main_results.tex").write_text(main_tex)
    (tdir / "robustness.tex").write_text(rob_tex)
    full = robustness_full_table(results_root)
    if full:
        (tdir / "robustness_full.tex").write_text(full["tex"])
        macros += "% combined-perturbation sweep (robustness_full/summary.csv)\n" + full["macros"]
        write_csv(csv_dir / "robustness_full.csv", full["rows"])
    (tdir / "numbers.tex").write_text(macros)
    write_csv(csv_dir / "main_results.csv", main)
    write_csv(csv_dir / "per_seed.csv", per_seed)
    write_csv(csv_dir / "robustness.csv", [{k: v for k, v in x.items() if k not in ("tex_config", "suffix")}
                                           for x in rob_long])
    if verbose:
        print(f"## Main results (threshold {threshold:.0%}; mean ± std over finished seeds)\n")
        print(main_md)
        print("\n## Robustness: success rate (mean ± std over seeds)\n")
        print(rob_md)
        if full:
            print("\n## Combined perturbations (full factorial)\n")
            print(full["md"])
        print(f"\nwrote {tdir}/{{main_results,robustness,robustness_full,numbers}}.tex and {csv_dir}/*.csv")
    return {"main": main, "per_seed": per_seed, "robustness": rob_long, "main_md": main_md, "rob_md": rob_md}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--paper-dir", type=Path, default=ROOT / "paper")
    p.add_argument("--csv-dir", type=Path, default=None, help="default: <results-root>/tables")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--running-hours", type=float, default=RUNNING_HOURS,
                   help="incomplete runs updated more recently than this count as still running")
    return p.parse_args(argv)


def main(argv=None):
    global RUNNING_HOURS
    a = parse_args(argv)
    RUNNING_HOURS = a.running_hours
    build(a.results_root, a.paper_dir, a.csv_dir or a.results_root / "tables", a.threshold)


if __name__ == "__main__":
    sys.exit(main())
