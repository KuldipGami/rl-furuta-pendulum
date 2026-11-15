"""Feasibility check for the energy swing-up + LQR baseline.

Runs the classical controller on FurutaSim directly (no Gymnasium env):
  1. N episodes from hanging (+/-0.05 uniform noise on every state) on nominal
     FurutaParams(), 500 steps (10 s) each;
  2. a robustness sweep over pendulum mass/length/friction scales
     {0.7, 1.0, 1.3} (full factorial) x actuation delay {0, 10, 20} ms, with the
     controller tuned on nominal parameters.

Success = |alpha| < 10 deg continuously for >= 3 s AND |theta| never exceeds
theta_limit (the env terminates there). Balancing while violating the arm
limit is counted separately.

Usage:
    uv run python scripts/check_baseline.py [--episodes 20] [--sweep-episodes 5]
                                            [--no-sweep] [--no-plot]
"""

from __future__ import annotations

import argparse
import ast
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from furuta.control.energy_lqr import EnergySwingUpLQR, balance_metrics, rollout  # noqa: E402
from furuta.sim.params import FurutaParams  # noqa: E402

SCALES = (0.7, 1.0, 1.3)
DELAYS = (0.0, 0.01, 0.02)


def run_batch(params: FurutaParams, n: int, rng: np.random.Generator, n_steps: int = 500,
              ctrl_params: FurutaParams | None = None, gains: dict | None = None):
    """n episodes from hanging; the controller is built from ctrl_params (default: nominal)."""
    ctrl = EnergySwingUpLQR(ctrl_params or FurutaParams(), **(gains or {}))
    results, trajs = [], []
    for _ in range(n):
        x0 = np.array([0.0, math.pi, 0.0, 0.0]) + rng.uniform(-0.05, 0.05, 4)
        tr = rollout(ctrl, params, x0, n_steps)
        results.append(balance_metrics(tr["x"], params))
        trajs.append(tr)
    return results, trajs


def summarise(results) -> dict:
    tb = [r["time_to_balance"] for r in results if r["success"]]
    return {
        "n": len(results),
        "success": sum(r["success"] for r in results),
        "balanced": sum(r["balanced"] for r in results),
        "limit_exceeded": sum(r["arm_limit_exceeded"] for r in results),
        "tb_mean": float(np.mean(tb)) if tb else float("nan"),
        "tb_max": float(np.max(tb)) if tb else float("nan"),
        "max_theta": max(r["max_abs_theta"] for r in results),
        "max_theta_dot": max(r["max_abs_theta_dot"] for r in results),
    }


def plot_trajectory(tr: dict, params: FurutaParams, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, x = tr["t"], tr["x"]
    alpha = (x[:, 1] + math.pi) % (2 * math.pi) - math.pi
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(t, x[:, 0], label=r"$\theta$ (arm)")
    for s in (-1, 1):
        ax[0].axhline(s * params.theta_limit, color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("arm angle [rad]")
    ax[0].legend(loc="upper right")
    ax[1].plot(t, np.degrees(alpha), label=r"$\alpha$ (pendulum, 0 = upright)")
    ax[1].axhspan(-10, 10, color="g", alpha=0.15)
    ax[1].set_ylabel("pendulum angle [deg]")
    ax[1].legend(loc="upper right")
    ax[2].step(t[:-1], tr["action"], where="post", label="action (u / a_max)")
    lqr = tr["lqr"].astype(float)
    ax[2].fill_between(t[:-1], -1, 1, where=lqr > 0, color="orange", alpha=0.15, step="post",
                       label="LQR mode")
    ax[2].set_ylabel("normalised accel")
    ax[2].set_xlabel("time [s]")
    ax[2].legend(loc="upper right")
    fig.suptitle("Energy swing-up + LQR, nominal parameters")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--sweep-episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--gains", default="{}", help="dict literal of gain overrides, e.g. \"{'k_theta': 12}\"")
    args = ap.parse_args()
    gains = ast.literal_eval(args.gains)

    p0 = FurutaParams()
    ctrl = EnergySwingUpLQR(p0, **gains)
    print("LQR gain K (u = -K x, x = [theta, alpha, theta_dot, alpha_dot]):",
          np.array2string(ctrl.K.ravel(), precision=2))
    print("swing-up gains:", {k: round(v, 3) for k, v in ctrl.gains.items()
                              if isinstance(v, float) and k not in ("R",)})

    # ---- nominal ------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    res, trajs = run_batch(p0, args.episodes, rng, gains=gains)
    s = summarise(res)
    print(f"\n=== Nominal: {s['n']} episodes, 10 s each ===")
    print(f"{'ep':>3} {'success':>7} {'t_bal[s]':>8} {'max|th|':>8} {'max|thd|':>8} {'limit!':>6}")
    for i, r in enumerate(res):
        tb = f"{r['time_to_balance']:.2f}" if r["balanced"] else "-"
        print(f"{i:>3} {str(r['success']):>7} {tb:>8} {r['max_abs_theta']:8.2f} "
              f"{r['max_abs_theta_dot']:8.2f} {str(r['arm_limit_exceeded']):>6}")
    print(f"success {s['success']}/{s['n']} ({100 * s['success'] / s['n']:.0f}%), "
          f"mean time-to-balance {s['tb_mean']:.2f} s (max {s['tb_max']:.2f} s), "
          f"max|theta| {s['max_theta']:.2f} rad (limit {p0.theta_limit:.2f}), "
          f"max|theta_dot| {s['max_theta_dot']:.1f} rad/s (omega_max {p0.omega_max}), "
          f"arm limit exceeded in {s['limit_exceeded']} episode(s)")

    if not args.no_plot:
        out = ROOT / "results" / "baseline" / "nominal_trajectory.png"
        plot_trajectory(trajs[0], p0, out)
        print(f"trajectory plot -> {out.relative_to(ROOT)}")

    if args.no_sweep:
        return

    # ---- robustness sweep ---------------------------------------------------
    n = args.sweep_episodes
    print(f"\n=== Robustness: mass x length x friction in {SCALES} (27 combos) x delay "
          f"{[int(d * 1000) for d in DELAYS]} ms, {n} episodes each, controller tuned on nominal ===")
    rows = {}
    for m, l, f, d in itertools.product(SCALES, SCALES, SCALES, DELAYS):
        p = p0.perturbed(mass_scale=m, length_scale=l, friction_scale=f, delay=d)
        r, _ = run_batch(p, n, np.random.default_rng(args.seed + 1), ctrl_params=p0, gains=gains)
        rows[(m, l, f, d)] = summarise(r)

    def marginal(idx: int, val: float, d: float) -> str:
        sel = [v for k, v in rows.items() if k[idx] == val and k[3] == d]
        ok = sum(v["success"] for v in sel)
        tot = sum(v["n"] for v in sel)
        return f"{100 * ok / tot:5.0f}%"

    print("success rate, marginalised over the other two scales:")
    print(f"{'factor':>9} {'scale':>5} | " + " ".join(f"{int(d * 1000):>4}ms" for d in DELAYS))
    for idx, name in enumerate(("mass", "length", "friction")):
        for v in SCALES:
            print(f"{name:>9} {v:5.1f} | " + " ".join(f"{marginal(idx, v, d):>6}" for d in DELAYS))

    print("\nper-delay totals:")
    print(f"{'delay':>6} {'success':>9} {'balanced':>9} {'limit!':>7} {'t_bal':>6} {'max|th|':>8}")
    for d in DELAYS:
        sel = [v for k, v in rows.items() if k[3] == d]
        tot = sum(v["n"] for v in sel)
        tbs = [v["tb_mean"] for v in sel if not math.isnan(v["tb_mean"])]
        print(f"{int(d * 1000):>4}ms {sum(v['success'] for v in sel):>4}/{tot:<4} "
              f"{sum(v['balanced'] for v in sel):>4}/{tot:<4} {sum(v['limit_exceeded'] for v in sel):>7} "
              f"{np.mean(tbs) if tbs else float('nan'):6.2f} {max(v['max_theta'] for v in sel):8.2f}")

    fails = [(k, v) for k, v in rows.items() if v["success"] < v["n"]]
    tot_ok = sum(v["success"] for v in rows.values())
    tot_n = sum(v["n"] for v in rows.values())
    print(f"\noverall sweep success {tot_ok}/{tot_n} ({100 * tot_ok / tot_n:.1f}%)")
    if fails:
        print("configs with failures (mass, length, friction, delay): success/n, limit exceeded")
        for k, v in fails:
            print(f"  {k}: {v['success']}/{v['n']}, limit exceeded {v['limit_exceeded']}")


if __name__ == "__main__":
    main()
