"""Robustness evaluation: success under pendulum mass/length/friction +/-30 % and 0-20 ms delay.

Main sim-to-real result of the paper. Every controller is evaluated on the
same perturbed dynamics with the same episode seeds (common random numbers);
learned methods are evaluated once PER TRAINING SEED and then aggregated
(mean +/- std across seeds, population std, ddof=0).

    uv run python scripts/robustness_eval.py                         # every method with checkpoints
    uv run python scripts/robustness_eval.py --methods lqr sac --episodes 10
    uv run python scripts/robustness_eval.py --full-factorial --workers 8

Methods (checkpoint sources, relative to --results-root, default results/):
    lqr           energy swing-up + LQR, tuned on nominal params (deterministic: one "seed")
    sac           sac/furuta/seed<N>/<best|final>.pt          (no domain randomization)
    sac_dr        sac/furuta_dr/seed<N>/<best|final>.pt       (domain randomization)
    sac_dr_vp01   sac/furuta_dr_vp01/seed<N>/<best|final>.pt  (DR + upright velocity penalty 0.01)
    pilco         --pilco-glob (default pilco/swingup_r3/seed*/policy.pt), see load_pilco()

Only directories named exactly ``seed<N>`` count; archived runs such as
``seed0_300k`` are ignored. Seeds without the requested checkpoint are
skipped with a warning.

Outputs (in --out, default results/robustness/):
    rows.csv         one row per method x seed x config (all EvalResult summary metrics)
    summary.csv      one row per method x config (mean/std across seeds)
    robustness.png   success rate vs factor value, one panel per factor
"""

from __future__ import annotations

import argparse
import glob
import math
import multiprocessing as mp
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from furuta.eval import mean_std, robustness_configs, robustness_grid, write_rows_csv  # noqa: E402
from furuta.sim.params import FurutaParams  # noqa: E402

torch.set_num_threads(1)

# method -> SAC results tag (None = not a SAC method)
SAC_TAGS = {"sac": "furuta", "sac_vp01": "furuta_vp01_nodr", "sac_dr": "furuta_dr", "sac_dr_vp01": "furuta_dr_vp01"}
METHODS = ("lqr", "sac", "sac_vp01", "sac_dr", "sac_dr_vp01", "pilco")
LABELS = {
    "lqr": "Energy + LQR",
    "sac": "SAC (no DR)",
    "sac_vp01": "SAC + vel. pen. (no DR)",
    "sac_dr": "SAC + DR",
    "sac_dr_vp01": "SAC + DR + vel. pen.",
    "pilco": "PILCO",
}
COLORS = {
    "lqr": "#333333",
    "sac": "#1f77b4",
    "sac_vp01": "#9467bd",
    "sac_dr": "#ff7f0e",
    "sac_dr_vp01": "#2ca02c",
    "pilco": "#d62728",
}
MARKERS = {"lqr": "s", "sac": "o", "sac_vp01": "P", "sac_dr": "^", "sac_dr_vp01": "v", "pilco": "D"}
DEFAULT_PILCO_GLOB = "pilco/swingup_r3/seed*/policy.pt"  # the swing-up run that succeeded

FACTORS = ("mass", "length", "friction", "delay")
FACTOR_KEYS = {"mass": "mass_scale", "length": "length_scale", "friction": "friction_scale", "delay": "delay"}
CONFIG_KEYS = ("mass_scale", "length_scale", "friction_scale", "delay")
SEED_DIR_RE = re.compile(r"^seed(\d+)$")

# Per-seed metrics aggregated across seeds in summary.csv.
AGG_METRICS = ("success_rate", "ttb_mean", "violation_rate", "mean_return", "mean_length")


# --------------------------------------------------------------------------- discovery
def discover_seed_checkpoints(tag_dir: Path, checkpoint: str = "best") -> list[tuple[int, Path]]:
    """``[(seed, path)]`` for ``tag_dir/seed<N>/<checkpoint>.pt``, sorted by seed.

    Ignores anything not named exactly ``seed<N>`` (e.g. archived ``seed0_300k``)
    and warns about seed dirs that lack the requested checkpoint.
    """
    out: list[tuple[int, Path]] = []
    if not tag_dir.is_dir():
        return out
    for d in tag_dir.iterdir():
        m = SEED_DIR_RE.match(d.name)
        if not d.is_dir() or not m:
            continue
        ck = d / f"{checkpoint}.pt"
        if ck.is_file():
            if checkpoint == "best" and not (d / "final.pt").exists() and (d / "resume.pt").exists():
                warnings.warn(f"{d}: training appears to be in progress (no final.pt); "
                              f"using current {ck.name}", stacklevel=2)
            out.append((int(m.group(1)), ck))
        else:
            warnings.warn(f"{d}: no {ck.name}, skipping this seed", stacklevel=2)
    return sorted(out)


def discover_pilco(results_root: Path, pattern: str = DEFAULT_PILCO_GLOB) -> list[tuple[int, Path]]:
    """PILCO checkpoints matching ``pattern`` (relative to results_root, or absolute).

    The seed is parsed from the checkpoint's parent dir (``seed<N>``); archived
    dirs like ``seed0_old`` are ignored.
    """
    full = pattern if os.path.isabs(pattern) else str(results_root / pattern)
    paths = sorted(Path(p) for p in glob.glob(full))
    out = []
    for p in paths:
        m = SEED_DIR_RE.match(p.parent.name)
        if m and p.is_file():
            out.append((int(m.group(1)), p))
    return sorted(out)


def discover_jobs(methods: Sequence[str], results_root: Path, checkpoint: str = "best",
                  pilco_glob: str = DEFAULT_PILCO_GLOB, strict: bool = False
                  ) -> list[tuple[str, int, str | None]]:
    """``[(method, seed, checkpoint_path or None)]`` for every available seed.

    Methods without any checkpoint are dropped with a warning (``strict``
    only changes the warning text: the method was requested explicitly).
    """
    jobs: list[tuple[str, int, str | None]] = []
    for m in methods:
        if m == "lqr":
            jobs.append(("lqr", 0, None))
            continue
        if m in SAC_TAGS:
            found = discover_seed_checkpoints(results_root / "sac" / SAC_TAGS[m], checkpoint)
        elif m == "pilco":
            found = discover_pilco(results_root, pilco_glob)
        else:
            raise ValueError(f"unknown method {m!r}")
        if not found:
            if strict:
                warnings.warn(f"method {m!r}: no checkpoints found, skipping", stacklevel=2)
            continue
        jobs.extend((m, s, str(p)) for s, p in found)
    return jobs


# --------------------------------------------------------------------------- policies
def load_pilco(path: str | Path, k: int = 5):
    """PILCO LOADER STUB -- adjust once the PILCO trainer exists.

    Assumed format: ``torch.save({"policy_state": RBFPolicy.state_dict(),
    "policy_kwargs": {...RBFPolicy(**kwargs)...}, ["zoh_k": 5]}, path)``.
    Returns a ``ZOHController`` (0.1 s policy held for ``k`` 50 Hz env steps).
    """
    from furuta.agents.pilco import RBFPolicy, ZOHController

    ck = torch.load(path, map_location="cpu", weights_only=False)
    policy = RBFPolicy(**ck.get("policy_kwargs", {}))
    policy.load_state_dict(ck["policy_state"])
    policy.eval()
    return ZOHController(policy, k=int(ck.get("zoh_k", k)))


def load_policy(method: str, path: str | None, base_params: FurutaParams):
    if method == "lqr":
        from furuta.control.energy_lqr import EnergySwingUpLQR

        return EnergySwingUpLQR(base_params)  # tuned on NOMINAL params, never sees the perturbation
    if method in SAC_TAGS:
        from furuta.agents.sac import SACAgent

        agent = SACAgent.load(path)
        agent.actor.eval()
        return agent
    if method == "pilco":
        return load_pilco(path)
    raise ValueError(f"unknown method {method!r}")


def make_env(params: FurutaParams):
    from furuta.envs import FurutaEnv

    return FurutaEnv(params)  # same 50 Hz env (and reward) as the SAC eval env


# --------------------------------------------------------------------------- evaluation
def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    warnings.simplefilter("ignore", DeprecationWarning)


def run_job(job: tuple[str, int, str | None], grid: dict[str, Any], n_episodes: int, seed: int
            ) -> list[dict[str, Any]]:
    """Evaluate one (method, seed) checkpoint on every configuration of ``grid``."""
    torch.set_num_threads(1)
    method, train_seed, path = job
    base = FurutaParams()
    policy = load_policy(method, path, base)
    rows = robustness_grid(policy, make_env, base, n_episodes=n_episodes, seed=seed, **grid)
    if path is None:
        ck = ""
    elif Path(path).resolve().is_relative_to(ROOT):
        ck = str(Path(path).resolve().relative_to(ROOT))
    else:
        ck = str(path)
    return [{"method": method, "seed": train_seed, "checkpoint": ck, **r} for r in rows]


def _run_job_safe(args):
    job = args[0]
    t0 = time.time()
    try:
        return job, run_job(*args), None, time.time() - t0
    except Exception as e:  # e.g. checkpoint being rewritten by a running trainer
        return job, [], f"{type(e).__name__}: {e}", time.time() - t0


def evaluate_jobs(jobs, grid, n_episodes, seed, workers=4, verbose=True) -> list[dict[str, Any]]:
    tasks = [(job, grid, n_episodes, seed) for job in jobs]
    rows: list[dict[str, Any]] = []

    def collect(res):
        job, r, err, dt = res
        tag = f"{job[0]} seed{job[1]}"
        if err:
            warnings.warn(f"{tag} failed: {err}", stacklevel=2)
        elif verbose:
            print(f"  done {tag:<22} {dt:6.1f} s", flush=True)
        rows.extend(r)

    if workers <= 1 or len(tasks) <= 1:
        _worker_init()
        for t in tasks:
            collect(_run_job_safe(t))
    else:
        ctx = mp.get_context("fork")  # fork: works when this file is imported by path (tests)
        with ctx.Pool(min(workers, len(tasks)), initializer=_worker_init) as pool:
            for res in pool.imap_unordered(_run_job_safe, tasks):
                collect(res)
    order = {m: i for i, m in enumerate(METHODS)}
    rows.sort(key=lambda r: (order.get(r["method"], 99), r["seed"]))  # stable: config order kept
    return rows


# --------------------------------------------------------------------------- aggregation
def _config_key(r: dict[str, Any]) -> tuple:
    return tuple(round(float(r[k]), 9) for k in CONFIG_KEYS)


def aggregate(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (method, config): mean and std across seeds of each per-seed metric.

    ``ttb_mean_mean`` averages the per-seed mean time-to-balance over seeds
    with at least one success (``ttb_n_seeds`` of them); NaN if none.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["method"], _config_key(r)), []).append(r)
    out = []
    for (method, _), rs in groups.items():
        first = rs[0]
        row = {"method": method, **{k: first[k] for k in CONFIG_KEYS}, "sweep": first.get("sweep", ""),
               "n_seeds": len(rs), "seeds": " ".join(str(r["seed"]) for r in rs),
               "n_episodes_total": int(sum(int(r["n_episodes"]) for r in rs))}
        for m in AGG_METRICS:
            mu, sd, n = mean_std([float(r[m]) for r in rs])
            row[f"{m}_mean"], row[f"{m}_std"] = mu, sd
            if m == "ttb_mean":
                row["ttb_n_seeds"] = n
        out.append(row)
    return out


def factor_curve(summary: Sequence[dict[str, Any]], method: str, factor: str,
                 nominal: tuple[float, ...] = (1.0, 1.0, 1.0, 0.0)):
    """(x, mean, std) of success rate along ``factor`` with the other factors nominal."""
    idx = CONFIG_KEYS.index(FACTOR_KEYS[factor])
    pts = []
    for r in summary:
        if r["method"] != method:
            continue
        cfg = [float(r[k]) for k in CONFIG_KEYS]
        if all(math.isclose(cfg[i], nominal[i], abs_tol=1e-9) for i in range(4) if i != idx):
            pts.append((cfg[idx], float(r["success_rate_mean"]), float(r["success_rate_std"])))
    pts.sort()
    if not pts:
        return np.array([]), np.array([]), np.array([])
    x, m, s = (np.array(v) for v in zip(*pts))
    return x, m, np.nan_to_num(s)


# --------------------------------------------------------------------------- output
def plot_summary(summary: Sequence[dict[str, Any]], path: Path, nominal=(1.0, 1.0, 1.0, 0.0)) -> None:
    methods = [m for m in METHODS if any(r["method"] == m for r in summary)]
    xlabels = {"mass": "Pendulum mass (x nominal)", "length": "Pendulum length (x nominal)",
               "friction": "Pendulum friction (x nominal)", "delay": "Actuation delay [ms]"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, f in zip(axes, FACTORS):
        scale = 1000.0 if f == "delay" else 1.0
        nom_x = nominal[CONFIG_KEYS.index(FACTOR_KEYS[f])] * scale
        ax.axvline(nom_x, color="0.8", lw=0.8, ls="--", zorder=0)
        for m in methods:
            x, mu, sd = factor_curve(summary, m, f, nominal)
            if x.size == 0:
                continue
            x = x * scale
            ax.plot(x, mu, color=COLORS[m], marker=MARKERS[m], ms=4, lw=1.5, label=LABELS[m])
            ax.fill_between(x, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=COLORS[m],
                            alpha=0.15, lw=0)
        ax.set_xlabel(xlabels[f])
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("Success rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def config_label(r: dict[str, Any], nominal=(1.0, 1.0, 1.0, 0.0)) -> str:
    cfg = [float(r[k]) for k in CONFIG_KEYS]
    parts = []
    for i, f in enumerate(FACTORS):
        if not math.isclose(cfg[i], nominal[i], abs_tol=1e-9):
            parts.append(f"delay {cfg[i] * 1000:.0f}ms" if f == "delay" else f"{f} x{cfg[i]:.2f}")
    return ", ".join(parts) or "nominal"


def format_table(summary: Sequence[dict[str, Any]]) -> str:
    """Rows = configs, columns = methods: 'success mean+/-std  (ttb s)'."""
    methods = [m for m in METHODS if any(r["method"] == m for r in summary)]
    configs: list[tuple] = []
    for r in summary:
        if _config_key(r) not in configs:
            configs.append(_config_key(r))
    lut = {(r["method"], _config_key(r)): r for r in summary}
    labels = {k: config_label(next(r for r in summary if _config_key(r) == k)) for k in configs}
    w0 = max(8, *(len(v) for v in labels.values()))
    w = 22
    head = f"{'config':<{w0}} | " + " | ".join(
        f"{LABELS[m] + ' (n=' + str(max(r['n_seeds'] for r in summary if r['method'] == m)) + ')':<{w}}"
        for m in methods)
    lines = [head, "-" * len(head)]
    for k in configs:
        cells = []
        for m in methods:
            r = lut.get((m, k))
            if r is None:
                cells.append(f"{'-':<{w}}")
                continue
            ttb = r["ttb_mean_mean"]
            ttb_s = f"{ttb:.2f}s" if np.isfinite(ttb) else "  -  "
            cells.append(f"{r['success_rate_mean']:.2f}±{r['success_rate_std']:.2f}  ttb {ttb_s:<6}"[:w].ljust(w))
        lines.append(f"{labels[k]:<{w0}} | " + " | ".join(cells))
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=None,
                   help="default: all methods with checkpoints")
    p.add_argument("--checkpoint", choices=("best", "final"), default="best",
                   help="SAC checkpoint per seed (ignored for lqr/pilco)")
    p.add_argument("--episodes", type=int, default=20, help="episodes per configuration")
    p.add_argument("--seed", type=int, default=0, help="episode i of every config uses seed+i")
    p.add_argument("--full-factorial", action="store_true",
                   help="Cartesian product (81 configs) instead of one-at-a-time (9)")
    p.add_argument("--mass-scales", type=float, nargs="+", default=[0.7, 1.0, 1.3])
    p.add_argument("--length-scales", type=float, nargs="+", default=[0.7, 1.0, 1.3])
    p.add_argument("--friction-scales", type=float, nargs="+", default=[0.7, 1.0, 1.3])
    p.add_argument("--delays", type=float, nargs="+", default=[0.0, 0.01, 0.02], help="[s]")
    p.add_argument("--workers", type=int, default=4, help="parallel (method, seed) evaluations")
    p.add_argument("--results-root", type=Path, default=ROOT / "results")
    p.add_argument("--pilco-glob", default=DEFAULT_PILCO_GLOB, help="relative to --results-root")
    p.add_argument("--out", type=Path, default=None, help="default: <results-root>/robustness")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def grid_from_args(args) -> dict[str, Any]:
    return {"mass_scales": tuple(args.mass_scales), "length_scales": tuple(args.length_scales),
            "friction_scales": tuple(args.friction_scales), "delays": tuple(args.delays),
            "full_factorial": bool(args.full_factorial)}


def main(argv=None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    out = args.out or args.results_root / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    grid = grid_from_args(args)
    n_cfg = len(robustness_configs(FurutaParams(), **grid))

    methods = args.methods or list(METHODS)
    jobs = discover_jobs(methods, args.results_root, args.checkpoint, args.pilco_glob,
                         strict=args.methods is not None)
    if not jobs:
        raise SystemExit("nothing to evaluate")
    per_method = {m: [s for mm, s, _ in jobs if mm == m] for m in METHODS if any(j[0] == m for j in jobs)}
    print(f"{n_cfg} configs x {args.episodes} episodes, checkpoint={args.checkpoint}, "
          f"workers={args.workers}")
    for m, seeds in per_method.items():
        print(f"  {m:<12} seeds {seeds}")

    t0 = time.time()
    rows = evaluate_jobs(jobs, grid, args.episodes, args.seed, args.workers)
    if not rows:
        raise SystemExit("all evaluations failed")
    summary = aggregate(rows)
    write_rows_csv(rows, str(out / "rows.csv"))
    write_rows_csv(summary, str(out / "summary.csv"))
    if not args.no_plot:
        plot_summary(summary, out / "robustness.png")
    print(f"\nSuccess rate mean±std across seeds ({args.episodes} episodes/config), "
          f"ttb = mean time to balance [s]; {time.time() - t0:.0f} s total\n")
    print(format_table(summary))
    print(f"\nwrote {out / 'rows.csv'}, {out / 'summary.csv'}"
          + ("" if args.no_plot else f", {out / 'robustness.png'}"))
    return summary


if __name__ == "__main__":
    main()
