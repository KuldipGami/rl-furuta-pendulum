"""How small a model error breaks the PILCO swing-up policy? (fine-grained, one factor at a time)

    uv run python scripts/pilco_sensitivity.py            # -> results/robustness/pilco_sensitivity.csv

Uses the same loader, environment and evaluation harness as robustness_eval.py.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import robustness_eval as rob  # noqa: E402
from furuta.eval import evaluate  # noqa: E402
from furuta.sim.params import FurutaParams  # noqa: E402

GRID = [("nominal", None, None)]
GRID += [("length_scale", "length_scale", v) for v in (0.99, 0.98, 0.95, 1.02, 1.05)]
GRID += [("mass_scale", "mass_scale", v) for v in (0.98, 0.95, 0.9, 1.05, 1.1)]
GRID += [("friction_scale", "friction_scale", v) for v in (0.95, 0.9, 1.1)]
GRID += [("delay", "delay", v) for v in (0.002, 0.005)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=str(ROOT / "results/pilco/swingup_r3/seed1/policy.pt"))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=Path, default=ROOT / "results/robustness/pilco_sensitivity.csv")
    args = ap.parse_args()

    policy = rob.load_pilco(args.policy)
    base = FurutaParams()
    rows = []
    for factor, key, value in GRID:
        params = base if key is None else base.perturbed(**{key: value})
        res = evaluate(policy, rob.make_env(params), n_episodes=args.episodes)
        row = {"factor": factor, "value": value if value is not None else "",
               "success_rate": res.success_rate, "violation_rate": res.violation_rate,
               "ttb_mean": res.ttb_mean, "mean_length": res.mean_length}
        rows.append(row)
        print(f"{factor:15s} {str(value):6s} success {res.success_rate:.2f}  "
              f"arm-limit violations {res.violation_rate:.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
