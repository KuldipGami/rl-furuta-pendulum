"""Plot SAC learning curves (mean ± std over seeds) and report learning efficiency.

    uv run python scripts/plot_sac.py                     # furuta and furuta_dr
    uv run python scripts/plot_sac.py --tags furuta --x env_seconds

Reads results/sac/<tag>/seed*/progress.csv, writes results/sac/learning_curves.png
and prints, per tag, the interaction needed to first reach >= 90 % success
(per seed, then mean ± std over seeds that got there).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from furuta.eval import aggregate_curves, interaction_to_threshold, mean_std  # noqa: E402

LABELS = {"furuta": "SAC (no DR)", "furuta_dr": "SAC + DR", "furuta_dr_vp01": "SAC + DR + vel. penalty"}


def load_runs(tag: str):
    runs = []
    # exact seed folders only (skips archived ones like seed0_300k)
    files = sorted((ROOT / "results" / "sac" / tag).glob("seed*/progress.csv"))
    for f in [f for f in files if re.fullmatch(r"seed\d+", f.parent.name)]:
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            runs.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["furuta", "furuta_dr"])
    ap.add_argument("--x", choices=["step", "env_seconds"], default="step")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sac" / "learning_curves.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for tag in args.tags:
        runs = load_runs(tag)
        if not runs:
            print(f"{tag}: no runs found")
            continue
        label = LABELS.get(tag, tag)
        eff = [interaction_to_threshold(r[args.x], r["success_rate"], args.threshold) for r in runs]
        m, s, n = mean_std(eff)
        final = mean_std([r["success_rate"][-1] for r in runs])
        print(f"{label:14s} seeds={len(runs)}  final success {final[0]:.2f} ± {final[1]:.2f}  "
              f"{args.x} to >= {args.threshold:.0%}: {m:,.0f} ± {s:,.0f} ({n}/{len(runs)} seeds reached)  "
              f"per-seed: {[None if np.isnan(e) else int(e) for e in eff]}")
        for ax, key in zip(axes, ["success_rate", "mean_return"]):
            agg = aggregate_curves([r[args.x] for r in runs], [r[key] for r in runs])
            ax.plot(agg["x"], agg["mean"], label=f"{label} (n={len(runs)})")
            lo, hi = agg["mean"] - agg["std"], agg["mean"] + agg["std"]
            if key == "success_rate":
                lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
            ax.fill_between(agg["x"], lo, hi, alpha=0.25)

    xlabel = "environment steps" if args.x == "step" else "interaction time [s]"
    axes[0].set(xlabel=xlabel, ylabel="eval success rate (20 eps)", ylim=(-0.05, 1.05))
    axes[0].axhline(args.threshold, ls="--", c="gray", lw=0.8)
    axes[1].set(xlabel=xlabel, ylabel="eval return")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("SAC on Furuta swing-up (evaluated on nominal parameters)")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
