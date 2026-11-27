"""Evaluate controllers for the real build on its model, through the emulated ESP32 link.

Every trial runs the exact hardware pipeline of scripts/hw_trials.py (binary protocol,
2400-count encoder, firmware accel/speed limits and arm-limit stop, re-zero at each
hanging start) against SimTransport, i.e. what the laptop will do on the real pendulum,
with the physics of configs/hardware.json (optionally perturbed).

Methods
    firmware     Python port of Hardware/InvertedPendulum (energy swing-up + pole placement);
                 it calibrates a = m g l / J on the real build, so it gets the true a here
    sac_vp01     SAC + upright-velocity penalty, trained on configs/hardware.json (hw_vp01)
    sac_dr_vp01  the same with domain randomization                       (hw_dr_vp01)

    uv run python scripts/hw_model_eval.py                 # ~10 min on 8 workers
    uv run python scripts/hw_model_eval.py --trials 5 --conditions nominal   # quick

Writes results/hw_model/{rows.csv,summary.csv} and paper/tables/{hw_model.tex,hw_numbers.tex}.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from furuta.sim.params import load_params  # noqa: E402

# name -> (label, hw_trials --sim-* arguments)
CONDITIONS = {
    "nominal": ("Nominal", {}),
    "len08": ("Length $\\times0.8$", {"length_scale": 0.8}),
    "len12": ("Length $\\times1.2$", {"length_scale": 1.2}),
    "fric3": ("Friction $\\times3$", {"friction_scale": 3.0}),
    "delay10": ("Delay $+$10\\,ms", {"extra_delay": 0.010}),
}
METHODS = {  # method -> (label, macro stem, SAC tag or None)
    "firmware": ("Firmware controller (port)", "Fw", None),
    "sac_vp01": ("SAC + penalty", "Vp", "hw_vp01"),
    "sac_dr_vp01": ("SAC + DR + penalty", "DrVp", "hw_dr_vp01"),
}
COND_MACRO = {"nominal": "Nom", "len08": "LenLo", "len12": "LenHi", "fric3": "Fric", "delay10": "Delay"}
THRESHOLD = 0.9


def _hw_trials():
    name = "hw_trials"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "hw_trials.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def seeds_for(tag: str, results: Path) -> list[tuple[int, Path]]:
    out = []
    for d in sorted((results / "sac" / tag).glob("seed*")):
        if (d / "best.pt").exists():
            out.append((int(d.name[4:]), d / "best.pt"))
    return out


def run_one(job) -> dict:
    method, seed, ckpt, cond, trials, out_root = job
    kw = CONDITIONS[cond][1]
    argv = ["--method", method, "--sim", "--trials", str(trials),
            "--out", str(out_root / method / f"seed{seed}" / cond)]
    if ckpt:
        argv += ["--checkpoint", str(ckpt)]
    if "length_scale" in kw:
        argv += ["--sim-length-scale", str(kw["length_scale"])]
    if "friction_scale" in kw:
        argv += ["--sim-friction-scale", str(kw["friction_scale"])]
    base = load_params(ROOT / "configs" / "hardware.json")
    if "extra_delay" in kw:
        argv += ["--sim-delay", str(base.delay + kw["extra_delay"])]
    # bring-up measures a from the swing period ('c' calibration) and flashes it as PEND_A, so
    # the firmware observer -- and the firmware controller -- use the true a of the build
    true = base.perturbed(length_scale=kw.get("length_scale", 1.0))
    argv += ["--pend-a", f"{true.a_gravity:.4f}"]
    with contextlib.redirect_stdout(io.StringIO()):
        s = _hw_trials().main(argv)
    return {"method": method, "seed": seed, "condition": cond, "n": s["n_episodes"],
            "success_rate": s["success_rate"], "ttb_mean": s["ttb_mean"],
            "violation_rate": s["violation_rate"], "max_abs_theta": s["max_abs_theta"]}


def steps_to_threshold(progress: Path) -> float:
    with open(progress) as f:
        for r in csv.DictReader(f):
            sr = float(r["success_rate"])
            if not math.isnan(sr) and sr >= THRESHOLD:
                return float(r["step"])
    return float("nan")


def fmt_pm(x, digits=2, scale=1.0, suffix=""):
    x = np.asarray([v for v in x if not math.isnan(v)], dtype=float) * scale
    if x.size == 0:
        return "---"
    if x.size == 1:
        return f"{x[0]:.{digits}f}{suffix}"
    return f"{x.mean():.{digits}f}{suffix} $\\pm$ {x.std():.{digits}f}{suffix}"


def write_outputs(rows, results: Path, out_dir: Path, tables: Path, conditions):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary, macros = [], []
    for method, (label, stem, tag) in METHODS.items():
        mrows = [r for r in rows if r["method"] == method]
        if not mrows:
            continue
        seeds = sorted({r["seed"] for r in mrows})
        steps = [steps_to_threshold(results / "sac" / tag / f"seed{s}" / "progress.csv")
                 for s in seeds] if tag else []
        reached = sum(not math.isnan(x) for x in steps)
        rec = {"method": method, "label": label, "n_seeds": len(seeds) if tag else 0,
               "reached": f"{reached}/{len(seeds)}" if tag else "---",
               "steps": fmt_pm(steps, 0, 1e-3, "k") if tag else "---"}
        macros += [f"\\newcommand{{\\hw{stem}NSeeds}}{{{len(seeds) if tag else 0}}}",
                   f"\\newcommand{{\\hw{stem}Reached}}{{{rec['reached']}}}",
                   f"\\newcommand{{\\hw{stem}Steps}}{{{rec['steps']}}}"]
        for cond in conditions:
            crows = [r for r in mrows if r["condition"] == cond]
            sr = [r["success_rate"] for r in crows]
            rec[cond] = fmt_pm(sr, 2) if len(sr) > 1 else (f"{sr[0]:.2f}" if sr else "---")
            macros.append(f"\\newcommand{{\\hw{stem}{COND_MACRO[cond]}}}{{{rec[cond]}}}")
            if cond == "nominal":
                ttb = [r["ttb_mean"] for r in crows]
                th = [r["max_abs_theta"] for r in crows]
                rec["ttb"] = fmt_pm(ttb, 2)
                rec["max_theta_deg"] = f"{math.degrees(max(th)):.0f}" if th else "---"
                macros += [f"\\newcommand{{\\hw{stem}TTB}}{{{rec['ttb']}}}",
                           f"\\newcommand{{\\hw{stem}MaxTheta}}{{{rec['max_theta_deg']}}}"]
        summary.append(rec)

    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    tables.mkdir(parents=True, exist_ok=True)
    head = "% generated by scripts/hw_model_eval.py -- do not edit by hand\n"
    (tables / "hw_numbers.tex").write_text(head + "\n".join(macros) + "\n")
    cols = "l" + "c" * (3 + len(conditions))
    lines = [head + f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             "Method & Seeds $\\geq$90\\,\\% & Steps to 90\\,\\% & TTB [s] & "
             + " & ".join(CONDITIONS[c][0] for c in conditions) + " \\\\", "\\midrule"]
    for rec in summary:
        lines.append(f"{rec['label']} & {rec['reached']} & {rec['steps']} & {rec.get('ttb', '---')} & "
                     + " & ".join(rec[c] for c in conditions) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (tables / "hw_model.tex").write_text("\n".join(lines) + "\n")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hw_model")
    ap.add_argument("--tables", type=Path, default=ROOT / "paper" / "tables")
    ap.add_argument("--workers", type=int, default=8)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    jobs = []
    for method in args.methods:
        tag = METHODS[method][2]
        seeds = seeds_for(tag, args.results) if tag else [(0, None)]
        if not seeds:
            print(f"skip {method}: no checkpoints in {args.results / 'sac' / tag}")
        for seed, ckpt in seeds:
            for cond in args.conditions:
                jobs.append((method, seed, ckpt, cond, args.trials, args.out / "runs"))
    print(f"{len(jobs)} jobs x {args.trials} trials on {args.workers} workers")
    rows = []
    with contextlib.ExitStack() as stack:
        if args.workers > 1:
            results = stack.enter_context(ProcessPoolExecutor(args.workers)).map(run_one, jobs)
        else:
            results = map(run_one, jobs)
        for r in results:
            rows.append(r)
            print(f"  {r['method']:12s} seed{r['seed']} {r['condition']:8s} "
                  f"success {r['success_rate']:.2f}  ttb {r['ttb_mean']:.2f}  "
                  f"viol {r['violation_rate']:.2f}  max|theta| {math.degrees(r['max_abs_theta']):.0f} deg",
                  flush=True)
    write_outputs(rows, args.results, args.out, args.tables, args.conditions)
    print(f"wrote {args.out}/rows.csv, summary.csv and {args.tables}/hw_model.tex, hw_numbers.tex")


if __name__ == "__main__":
    main()
