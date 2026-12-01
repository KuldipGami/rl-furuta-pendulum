"""Collect every physical trial into the paper: tables, figures and LaTeX macros.

    uv run python scripts/hw_report.py              # uses the cached emulator runs if present
    uv run python scripts/hw_report.py --emulate    # (re)run the emulator on the measured model

Reads results/hardware/<method>_hw_<time>/ (scripts/hw_trials.py output; pilots and batches
alike: every physical trial counts) and results/hardware/swing.csv (free swing).

Writes
    results/hardware/all_trials.csv           one row per physical trial (every trial)
    results/hardware/emulated_measured.csv    emulator on the measured model, per seed
    paper/tables/hw_real.tex                  per-method summary
    paper/tables/hw_real_seeds.tex            per seed: physical vs emulated
    paper/tables/hw_real_trials.tex           appendix: every trial (a longtable)
    paper/tables/hw_real_numbers.tex          \\hwReal* and \\hwSys* macros
    paper/figures/hw_sysid.png                free swing: measured vs fitted model
    paper/figures/hw_trajectories.png         every trial's pendulum and arm angle
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HW = ROOT / "results" / "hardware"
TABLES = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "figures"
MEASURED = ROOT / "configs" / "hardware_measured.json"
PEND_A = 118.7
DT = 0.02
SHORT = {"firmware": "Firmware", "sac_dr_vp01": "SAC + DR", "sac_vp01": "SAC (no DR)"}
THRESH_DEG = 10.0  # success: |alpha| < 10 deg held for 3 s (furuta.eval.metrics)

# method -> (label, macro stem, SAC tag, colour)
METHODS = {
    "firmware": ("Firmware controller", "Fw", None, "#2a78d6"),
    "sac_dr_vp01": ("SAC + DR + penalty", "Dr", "hw_dr_vp01", "#eb6834"),
    "sac_vp01": ("SAC + penalty (no DR)", "Vp", "hw_vp01", "#1baf7a"),
}


def _load(name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


# --------------------------------------------------------------------------- physical trials
def run_dirs():
    for d in sorted(HW.glob("*_hw_*")):
        if (d / "summary.json").exists() and (d / "trials.csv").exists():
            yield d


def train_seed(config: dict) -> int | None:
    m = re.search(r"seed(\d+)", str(config.get("checkpoint") or ""))
    return int(m.group(1)) if m else None


def collect() -> list[dict]:
    rows = []
    for d in run_dirs():
        cfg = json.loads((d / "summary.json").read_text())["config"]
        if cfg.get("sim"):
            continue
        method, seed = cfg["method"], train_seed(cfg)
        z = np.load(d / "trajectories.npz")
        with open(d / "trials.csv") as f:
            for r in csv.DictReader(f):
                i = int(r["trial"])
                a = np.asarray(z[f"trial{i:02d}_alphas"], float)
                th = np.asarray(z[f"trial{i:02d}_thetas"], float)
                up = np.abs(a) < math.radians(THRESH_DEG)
                best = cur = 0
                for u in up:
                    cur = cur + 1 if u else 0
                    best = max(best, cur)
                rows.append({
                    "method": method, "seed": "" if seed is None else seed, "run": d.name,
                    "trial": i, "success": int(r["success"]),
                    "time_to_balance": float(r["time_to_balance"]),
                    "time_upright_s": float(up.sum() * DT), "longest_hold_s": best * DT,
                    "final_abs_alpha_deg": float(np.degrees(np.abs(a[-100:]).mean())),
                    "max_abs_theta_deg": float(np.degrees(np.abs(th).max())),
                    "arm_violation": int(r["arm_violation"]), "settled": int(r["settled"]),
                    "mcu_dt_mean_ms": float(r["mcu_dt_mean_ms"]), "mcu_dt_std_ms": float(r["mcu_dt_std_ms"]),
                    "jitter_max_ms": float(r["jitter_max_ms"]),
                    "policy_latency_max_ms": float(r["policy_latency_max_ms"]),
                    "overruns": int(r["overruns"]),
                })
    return rows


# --------------------------------------------------------------------------- emulator
def _emulate_one(job):
    method, seed, trials = job
    argv = ["--method", method, "--sim", "--trials", str(trials), "--params", str(MEASURED),
            "--pend-a", str(PEND_A), "--out", str(HW / "emulated_runs" / f"{method}_seed{seed}")]
    if seed is not None:
        argv += ["--checkpoint", str(ROOT / "results" / "sac" / METHODS[method][2] / f"seed{seed}" / "best.pt")]
    with contextlib.redirect_stdout(io.StringIO()):
        s = _load("hw_trials").main(argv)
    return {"method": method, "seed": "" if seed is None else seed, "n": s["n_episodes"],
            "success_rate": s["success_rate"], "ttb_mean": s["ttb_mean"]}


def emulate(trials: int, workers: int) -> list[dict]:
    jobs = [("firmware", None, trials)] + [(m, s, trials) for m in ("sac_dr_vp01", "sac_vp01") for s in range(5)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_emulate_one, jobs))
    write_csv(HW / "emulated_measured.csv", rows)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def build_model_nominal() -> dict[tuple[str, str], float]:
    """Emulator on the pre-identification build model (hw_model_eval.py), nominal condition."""
    p = ROOT / "results" / "hw_model" / "rows.csv"
    if not p.exists():
        return {}
    return {(r["method"], str(r["seed"]) if r["method"] != "firmware" else ""): float(r["success_rate"])
            for r in read_csv(p) if r["condition"] == "nominal"}


# --------------------------------------------------------------------------- formatting
def mean_std(x, digits=2):
    x = np.asarray([v for v in x if not math.isnan(v)], float)
    if x.size == 0:
        return "---"
    if x.size == 1:
        return f"{x[0]:.{digits}f}"
    return f"{x.mean():.{digits}f} $\\pm$ {x.std():.{digits}f}"


def frac(rows):
    return f"{sum(r['success'] for r in rows)}/{len(rows)}"


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_")


def write_tables(rows, emu, sysfit):
    TABLES.mkdir(parents=True, exist_ok=True)
    head = "% generated by scripts/hw_report.py -- do not edit by hand\n"
    emu_by = {(r["method"], str(r["seed"])): float(r["success_rate"]) for r in emu}
    nominal = build_model_nominal()
    macros, summary = [], []

    for method, (label, stem, tag, _) in METHODS.items():
        mr = [r for r in rows if r["method"] == method]
        if not mr:
            continue
        seeds = sorted({r["seed"] for r in mr}, key=lambda s: (s == "", s))
        per_seed = [np.mean([r["success"] for r in mr if r["seed"] == s]) for s in seeds]
        good = sum(p >= 0.75 for p in per_seed) if tag else None
        succ = [r for r in mr if r["success"]]
        emu_vals = [emu_by.get((method, str(s))) for s in seeds]
        emu_vals = [v for v in emu_vals if v is not None]
        rec = {
            "label": label, "n": len(mr), "succ": frac(mr),
            "rate": f"{np.mean([r['success'] for r in mr]):.2f}",
            "seed_rate": mean_std(per_seed) if tag else "---",
            "good": f"{good}/{len(seeds)}" if tag else "---",
            "ttb": mean_std([r["time_to_balance"] for r in succ]),
            "upright": mean_std([r["time_upright_s"] for r in mr], 1),
            "theta": f"{max(r['max_abs_theta_deg'] for r in mr):.0f}",
            "emu": mean_std(emu_vals) if len(emu_vals) > 1 else (f"{emu_vals[0]:.2f}" if emu_vals else "---"),
        }
        summary.append(rec)
        macros += [f"\\newcommand{{\\hwReal{stem}N}}{{{rec['n']}}}",
                   f"\\newcommand{{\\hwReal{stem}Succ}}{{{rec['succ']}}}",
                   f"\\newcommand{{\\hwReal{stem}Rate}}{{{rec['rate']}}}",
                   f"\\newcommand{{\\hwReal{stem}SeedRate}}{{{rec['seed_rate']}}}",
                   f"\\newcommand{{\\hwReal{stem}Good}}{{{rec['good']}}}",
                   f"\\newcommand{{\\hwReal{stem}TTB}}{{{rec['ttb']}}}",
                   f"\\newcommand{{\\hwReal{stem}Upright}}{{{rec['upright']}}}",
                   f"\\newcommand{{\\hwReal{stem}Theta}}{{{rec['theta']}}}",
                   f"\\newcommand{{\\hwReal{stem}Emu}}{{{rec['emu']}}}"]

    lines = [head + "\\begin{tabular}{lcccccccc}", "\\toprule",
             "Method & Trials & Success & Per seed & Seeds $\\geq$3/4 & TTB [s] & Upright [s] & "
             "max $|\\theta|$ [$^\\circ$] & Emulated \\\\", "\\midrule"]
    for r in summary:
        lines.append(f"{r['label']} & {r['n']} & {r['succ']} & {r['seed_rate']} & {r['good']} & {r['ttb']} & "
                     f"{r['upright']} & {r['theta']} & {r['emu']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "hw_real.tex").write_text("\n".join(lines) + "\n")

    # per seed: physical vs emulated
    lines = [head + "\\begin{tabular}{llcccc}", "\\toprule",
             "Method & Seed & Physical & TTB [s] & Emulated, measured model & Emulated, build model \\\\",
             "\\midrule"]
    for method, (label, _, tag, _) in METHODS.items():
        mr = [r for r in rows if r["method"] == method]
        for s in sorted({r["seed"] for r in mr}, key=lambda s: (s == "", s)):
            sr = [r for r in mr if r["seed"] == s]
            e = emu_by.get((method, str(s)))
            nom = nominal.get((method, str(s)))
            lines.append(f"{label} & {s if s != '' else '---'} & {frac(sr)} & "
                         f"{mean_std([r['time_to_balance'] for r in sr if r['success']])} & "
                         f"{'---' if e is None else f'{e:.2f}'} & {'---' if nom is None else f'{nom:.2f}'} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    (TABLES / "hw_real_seeds.tex").write_text("\n".join(lines) + "\n")

    # appendix: every trial (a whole longtable: \\input cannot sit between longtable rows)
    hdr = ("Method & Seed & Time & \\# & Success & TTB [s] & Upright [s] & Hold [s] & "
           "End $|\\alpha|$ [$^\\circ$] & $|\\theta|_{\\max}$ [$^\\circ$] & Settled \\\\")
    lines = [head + "\\begin{longtable}{llccccccccc}", "\\toprule", hdr, "\\midrule", "\\endfirsthead",
             "\\toprule", hdr, "\\midrule", "\\endhead", "\\bottomrule", "\\endlastfoot"]
    for r in rows:
        ttb = "---" if math.isnan(r["time_to_balance"]) else f"{r['time_to_balance']:.2f}"
        when = re.sub(r".*_hw_(\d{8})_(\d{2})(\d{2})(\d{2})$", r"\2:\3", r["run"])
        lines.append(f"{SHORT[r['method']]} & {r['seed'] if r['seed'] != '' else '---'} & {when} & "
                     f"{r['trial'] + 1} & {'yes' if r['success'] else 'no'} & {ttb} & "
                     f"{r['time_upright_s']:.1f} & {r['longest_hold_s']:.1f} & {r['final_abs_alpha_deg']:.1f} & "
                     f"{r['max_abs_theta_deg']:.0f} & {'yes' if r['settled'] else 'no'} \\\\")
    lines.append("\\end{longtable}")
    (TABLES / "hw_real_trials.tex").write_text("\n".join(lines) + "\n")

    # timing, over every physical trial
    macros += [
        f"\\newcommand{{\\hwRealTrials}}{{{len(rows)}}}",
        f"\\newcommand{{\\hwRealDtMean}}{{{np.mean([r['mcu_dt_mean_ms'] for r in rows]):.2f}}}",
        f"\\newcommand{{\\hwRealDtStd}}{{{np.mean([r['mcu_dt_std_ms'] for r in rows]):.2f}}}",
        f"\\newcommand{{\\hwRealLatMax}}{{{max(r['policy_latency_max_ms'] for r in rows):.1f}}}",
        f"\\newcommand{{\\hwRealJitMax}}{{{1e3 * max(r['jitter_max_ms'] for r in rows):.0f}}}",
        f"\\newcommand{{\\hwRealOverruns}}{{{sum(r['overruns'] for r in rows)}}}",
        f"\\newcommand{{\\hwRealViolations}}{{{sum(r['arm_violation'] for r in rows)}}}",
        f"\\newcommand{{\\hwRealNotSettled}}{{{sum(1 - r['settled'] for r in rows)}}}",
    ]
    macros += [f"\\newcommand{{\\hwSys{k}}}{{{v}}}" for k, v in sysfit["macros"].items()]
    (TABLES / "hw_real_numbers.tex").write_text(head + "\n".join(macros) + "\n")
    return summary


# --------------------------------------------------------------------------- free swing
def fit_swing() -> dict:
    sysid = _load("sysid")
    data = sysid.load_csv(HW / "swing.csv")
    fit = sysid.fit_free_swing(data["t"], data["alpha"])
    tu, d, dt = sysid.prepare(data["t"], data["alpha"])
    model = sysid.simulate_free_swing(fit.omega_n, fit.beta, fit.gamma, fit.delta0, fit.ddelta0, len(tu), dt)
    from furuta.sim.params import load_params
    nominal = load_params(ROOT / "configs" / "hardware.json")
    J = nominal.m_p * nominal.g * nominal.l_p / nominal.a_gravity
    return {
        "t": tu, "measured": d, "model": model, "fit": fit,
        "macros": {
            "A": f"{fit.omega_n ** 2:.1f}", "ANominal": f"{nominal.a_gravity:.1f}",
            "AErr": f"{100 * (fit.omega_n ** 2 / nominal.a_gravity - 1):+.0f}",
            "Period": f"{2 * math.pi / fit.omega_n:.3f}",
            "Visc": f"{fit.beta:.2f}", "Coul": f"{fit.gamma:.2f}",
            "ViscNominal": f"{nominal.b_p / J:.2f}", "CoulNominal": f"{nominal.c_p / J:.2f}",
            "Rms": f"{math.degrees(fit.rms):.2f}",
            "Release": f"{math.degrees(abs(fit.delta0)):.0f}",
        },
    }


# --------------------------------------------------------------------------- figures
def _style(ax):
    ax.grid(True, color="#e5e4df", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9b9a94")
    ax.tick_params(colors="#55544f", labelsize=8)


def plot_sysid(sf: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, n = sf["t"], int(min(len(sf["t"]), 6.0 / (sf["t"][1] - sf["t"][0])))
    fig, ax = plt.subplots(figsize=(6.0, 2.4), dpi=200)
    ax.plot(t[:n], np.degrees(sf["measured"][:n]), color="#2a78d6", lw=2, label="measured (encoder)")
    ax.plot(t[:n], np.degrees(sf["model"][:n]), color="#eb6834", lw=1.4, ls="--", label="fitted model")
    ax.set_xlabel("time since release [s]", fontsize=9)
    ax.set_ylabel(r"$\alpha-\pi$ [deg]", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "hw_sysid.png")
    plt.close(fig)


def plot_trajectories(rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [m for m in METHODS if any(r["method"] == m for r in rows)]
    fig, axes = plt.subplots(len(present), 2, figsize=(7.0, 1.9 * len(present)), dpi=200,
                             sharex=True, squeeze=False)
    for k, method in enumerate(present):
        label, _, _, colour = METHODS[method]
        mr = [r for r in rows if r["method"] == method]
        for r in mr:
            z = np.load(HW / r["run"] / "trajectories.npz")
            a = np.degrees(np.abs(np.asarray(z[f"trial{r['trial']:02d}_alphas"], float)))
            th = np.degrees(np.asarray(z[f"trial{r['trial']:02d}_thetas"], float))
            t = np.arange(len(a)) * DT
            ls = "-" if r["success"] else ":"
            axes[k, 0].plot(t, a, color=colour, lw=0.8, alpha=0.55, ls=ls)
            axes[k, 1].plot(t, th, color=colour, lw=0.8, alpha=0.55, ls=ls)
        axes[k, 0].axhspan(0, THRESH_DEG, color="#e5e4df", zorder=0)
        axes[k, 0].set_ylim(0, 185)
        axes[k, 0].set_yticks([0, 90, 180])
        axes[k, 1].set_ylim(-185, 185)
        axes[k, 1].set_yticks([-180, 0, 180])
        note = " (dotted = failed)" if any(not r["success"] for r in mr) else ""
        axes[k, 0].set_title(f"{label}: {frac(mr)} trials succeed{note}", fontsize=8.5,
                             loc="left", color="#2b2a27")
        axes[k, 0].set_ylabel(r"$|\alpha|$ [deg]", fontsize=8.5)
        axes[k, 1].set_ylabel(r"arm $\theta$ [deg]", fontsize=8.5)
        for ax in axes[k]:
            _style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "hw_trajectories.png")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emulate", action="store_true", help="rerun the emulator on the measured model")
    ap.add_argument("--no-emulate", action="store_true",
                    help="skip the emulator (e.g. while physical trials run on this machine)")
    ap.add_argument("--emu-trials", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    rows = collect()
    if not rows:
        raise SystemExit(f"no physical trials in {HW}")
    write_csv(HW / "all_trials.csv", rows)
    cache = HW / "emulated_measured.csv"
    if args.no_emulate:
        emu = read_csv(cache) if cache.exists() else []
    elif args.emulate or not cache.exists():
        emu = emulate(args.emu_trials, args.workers)
    else:
        emu = read_csv(cache)
    sf = fit_swing()
    summary = write_tables(rows, emu, sf)
    plot_sysid(sf)
    plot_trajectories(rows)
    for r in summary:
        print(f"{r['label']:24s} {r['succ']:>6s} trials  per seed {r['seed_rate']:<16s} seeds>=3/4 {r['good']:>5s}  "
              f"TTB {r['ttb']:<16s} emulated {r['emu']}")
    print(f"{len(rows)} trials -> {HW / 'all_trials.csv'}, paper/tables/hw_real*.tex, "
          f"paper/figures/hw_sysid.png, hw_trajectories.png")


if __name__ == "__main__":
    main()
