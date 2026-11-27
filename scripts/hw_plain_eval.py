"""The hw_model_eval conditions in the plain training simulator (FurutaEnv, no emulated link).

Separates policy failures (fail here too) from link failures (pass here, fail through the
emulated ESP32 link in hw_model_eval.py).

    uv run python scripts/hw_plain_eval.py        # ~2 min -> results/hw_model/plain.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from furuta.agents.sac import SACAgent  # noqa: E402
from furuta.envs import FurutaEnv  # noqa: E402
from furuta.eval.robustness import robustness_grid  # noqa: E402
from furuta.sim.params import load_params  # noqa: E402

TAGS = ("hw_vp01", "hw_dr_vp01")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hw_model" / "plain.csv")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    base = load_params(ROOT / "configs" / "hardware.json")
    rows = []
    for tag in TAGS:
        for ckpt in sorted((ROOT / "results" / "sac" / tag).glob("seed*/best.pt")):
            agent = SACAgent.load(ckpt)
            agent.actor.eval()
            for r in robustness_grid(agent, FurutaEnv, base, mass_scales=(1.0,), length_scales=(0.8, 1.0, 1.2),
                                     friction_scales=(1.0, 3.0), delays=(base.delay, base.delay + 0.010),
                                     n_episodes=args.episodes):
                rows.append({"tag": tag, "seed": int(ckpt.parent.name[4:]), "length_scale": r["length_scale"],
                             "friction_scale": r["friction_scale"], "delay": r["delay"],
                             "success_rate": r["success_rate"]})
                print(f"{tag:11s} {ckpt.parent.name}  L{r['length_scale']:.1f} F{r['friction_scale']:.0f} "
                      f"D{r['delay'] * 1e3:.0f}ms  success {r['success_rate']:.2f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
