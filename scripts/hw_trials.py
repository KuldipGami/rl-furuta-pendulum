"""Run N controller trials on the real pendulum (HardwareFurutaEnv) and log everything.

    # 20 hardware trials (proposal), energy+LQR baseline / SAC checkpoint / PILCO policy
    uv run python scripts/hw_trials.py --method lqr --port /dev/ttyUSB0
    uv run python scripts/hw_trials.py --method sac_dr --checkpoint results/sac/furuta_dr/seed1/best.pt --port /dev/ttyUSB0
    uv run python scripts/hw_trials.py --method pilco --checkpoint results/pilco/swingup/seed0/policy.pt --port /dev/ttyUSB0

    # dry run of the identical pipeline on SimTransport (no hardware, faster than real time)
    uv run python scripts/hw_trials.py --method lqr --sim --trials 3

Policies are loaded with scripts/robustness_eval.py's ``load_policy`` (same
loaders as the sim robustness study: EnergySwingUpLQR on nominal params,
SACAgent.load, PILCO policy.pt wrapped in ZOHController). Metrics come from
``furuta.eval.evaluate(record=True)``: success = |alpha| <= 10 deg for >= 3 s
with the arm never beyond +/-180 deg.

Outputs (--out, default results/hardware/<method>_<sim|hw>_<timestamp>/):
    trials.csv        one row per trial: success, time to balance, return, length,
                      arm violation, max |theta|, settle info, timing jitter stats
    summary.json      EvalResult.summary() + timing aggregates + run config
    trajectories.npz  per trial: obs, actions, rewards, alphas, thetas, t, jitter, mcu_dt, flags

Safety: Ctrl-C sends an E-stop to the MCU (driver disabled, latched).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from furuta.eval import evaluate  # noqa: E402
from furuta.sim.params import FurutaParams, load_params  # noqa: E402

METHODS = ("firmware", "lqr", "sac", "sac_vp01", "sac_dr", "sac_dr_vp01", "pilco")
NEEDS_KICK = {"lqr", "pilco"}  # policies that do nothing at a perfectly still hanging start


def _robustness_module():
    """Import scripts/robustness_eval.py by path (scripts/ is not a package)."""
    name = "robustness_eval"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "robustness_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class StartKick:
    """Policy wrapper: a short arm pulse at episode start if the pendulum is at rest.

    The energy swing-up law pumps with sign(alpha_dot cos alpha), which is 0 for a
    pendulum hanging perfectly still -- in simulation FurutaEnv's initial-state
    noise breaks the symmetry, on hardware (and SimTransport) nothing does.
    """

    def __init__(self, policy, accel_norm: float = 0.3, steps: int = 3, rate_tol: float = 0.05,
                 deterministic: bool = True):
        from furuta.eval.evaluate import _PolicyAdapter  # uniform act/reset over policy styles

        self.policy = _PolicyAdapter(policy, deterministic=deterministic)
        self.accel_norm, self.steps, self.rate_tol = accel_norm, steps, rate_tol
        self.reset()

    def reset(self):
        self._k, self._kicking = 0, None
        self.policy.reset()

    def act(self, obs):
        if self._kicking is None:
            self._kicking = abs(float(obs[4])) < self.rate_tol
        a = self.policy(obs)
        if self._kicking and self._k < self.steps:
            a = np.array([self.accel_norm], dtype=np.float32)
        self._k += 1
        return a


class TimingRecorder(gym.Wrapper):
    """Collects the hardware env's per-step timing/status info for every episode."""

    STEP_KEYS = ("jitter", "mcu_dt", "policy_latency", "cmd_rtt", "overrun", "flags")

    def __init__(self, env):
        super().__init__(env)
        self.episodes: list[dict] = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episodes.append({"settled": bool(info.get("settled", True)),
                              "settle_s": float(info.get("settle_s", float("nan"))),
                              **{k: [] for k in self.STEP_KEYS}})
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        ep = self.episodes[-1]
        for k in self.STEP_KEYS:
            ep[k].append(info.get(k, float("nan")))
        return obs, r, term, trunc, info


def make_env(args, params: FurutaParams):
    from furuta.hardware import (FirmwareConfig, HardwareFurutaEnv, ResetConfig, SerialTransport,
                                 SimTransport)

    if args.sim:
        true = params.perturbed(mass_scale=args.sim_mass_scale, length_scale=args.sim_length_scale,
                                friction_scale=args.sim_friction_scale, delay=args.sim_delay)
        # the firmware observer uses the compiled PEND_A: --pend-a if given (on the real
        # build PEND_A comes from the `c` calibration), else the model's a
        fw = FirmwareConfig.esp32(encoder_cpr=args.sim_cpr or None,
                                  obs_a=args.pend_a if args.pend_a else params.a_gravity)
        transport = SimTransport(true, firmware=fw)
    else:
        if not args.port:
            raise SystemExit("--port is required for hardware trials (or pass --sim)")
        transport = SerialTransport(args.port, args.baud)
    # re-zero the encoder at every settled hanging start, so a slipped stick or a boot
    # with the pendulum not hanging cannot shift alpha
    env = HardwareFurutaEnv(transport, params=params, max_episode_steps=args.max_steps,
                            reset_config=ResetConfig(rezero_encoder=True))
    env.connect()
    return env


def _stat(x, fn):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))],
                   dtype=float)
    return float(fn(x)) if x.size else float("nan")


def trial_rows(res, episodes) -> list[dict]:
    rows = []
    for i in range(res.n_episodes):
        ep = episodes[i] if i < len(episodes) else {}
        jit = ep.get("jitter", [])
        rows.append({
            "trial": i,
            "seed": res.seeds[i],
            "success": int(res.success[i]),
            "time_to_balance": res.time_to_balance[i],
            "return": res.returns[i],
            "length": res.lengths[i],
            "arm_violation": int(res.terminated[i]),
            "max_abs_theta": res.max_abs_theta[i],
            "settled": int(ep.get("settled", True)),
            "settle_s": ep.get("settle_s", float("nan")),
            "jitter_mean_ms": 1e3 * _stat(jit, np.mean),
            "jitter_max_ms": 1e3 * _stat(np.abs(jit), np.max) if len(jit) else float("nan"),
            "mcu_dt_mean_ms": 1e3 * _stat(ep.get("mcu_dt", []), np.mean),
            "mcu_dt_std_ms": 1e3 * _stat(ep.get("mcu_dt", []), np.std),
            "policy_latency_max_ms": 1e3 * _stat(ep.get("policy_latency", []), np.max),
            "overruns": int(np.sum(ep.get("overrun", []))),
            "flags_seen": int(np.bitwise_or.reduce(np.asarray(ep.get("flags", [0]), dtype=int)))
            if ep.get("flags") else 0,
        })
    return rows


def save_outputs(out: Path, res, episodes, config: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = trial_rows(res, episodes)
    with open(out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    arrays = {}
    for i, tr in enumerate(res.trajectories or []):
        for k, v in tr.items():
            arrays[f"trial{i:02d}_{k}"] = np.asarray(v)
        ep = episodes[i] if i < len(episodes) else {}
        for k in ("jitter", "mcu_dt", "flags"):
            arrays[f"trial{i:02d}_{k}"] = np.asarray(ep.get(k, []), dtype=float)
    np.savez_compressed(out / "trajectories.npz", **arrays)
    summary = {**res.summary(),
               "jitter_max_ms": max((r["jitter_max_ms"] for r in rows), default=float("nan")),
               "overruns": sum(r["overruns"] for r in rows),
               "not_settled": sum(1 - r["settled"] for r in rows),
               "config": config}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--checkpoint", default=None, help="SAC .pt or PILCO policy.pt (not for lqr)")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="trial i uses seed+i (policy RNG only on hardware)")
    ap.add_argument("--max-steps", type=int, default=500, help="steps per trial (500 = 10 s)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--params", type=Path, default=None,
                    help="model JSON (default: params.json next to --checkpoint, else configs/hardware.json)")
    ap.add_argument("--pend-a", type=float, default=None,
                    help="m g l / J from the firmware's 'c' calibration (default: model); used by the "
                         "firmware method and, with --sim, by the emulated firmware observer")
    ap.add_argument("--kick-steps", type=int, default=None,
                    help="arm pulse at start if the pendulum is still (0 = off); see StartKick")
    ap.add_argument("--kick-accel", type=float, default=0.3, help="normalized pulse amplitude")
    ap.add_argument("--pause", action="store_true", help="wait for Enter before each trial")
    ap.add_argument("--sim", action="store_true", help="dry run on SimTransport (virtual time)")
    ap.add_argument("--sim-cpr", type=int, default=2400, help="sim encoder CPR (0 = exact angle)")
    ap.add_argument("--sim-delay", type=float, default=None,
                    help="sim actuation delay [s] (default: the model's delay)")
    ap.add_argument("--sim-mass-scale", type=float, default=1.0)
    ap.add_argument("--sim-length-scale", type=float, default=1.0)
    ap.add_argument("--sim-friction-scale", type=float, default=1.0)
    return ap.parse_args(argv)


def resolve_params(args) -> FurutaParams:
    """The model the policy was trained on: --params, else the checkpoint's params.json."""
    if args.params is None and args.checkpoint:
        cand = Path(args.checkpoint).parent / "params.json"
        if cand.exists():
            args.params = cand
    if args.params is None:
        args.params = ROOT / "configs" / "hardware.json"
    path = Path(args.params)
    raw = json.loads(path.read_text())
    if "pendulum" in raw or any(k.startswith("_") for k in raw):
        return FurutaParams.from_json(path)
    return FurutaParams(**raw)  # params.json written by train_sac.py (plain field dump)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.method not in ("lqr", "firmware") and not args.checkpoint:
        raise SystemExit(f"--checkpoint is required for method {args.method!r}")
    params = resolve_params(args)
    print(f"model: {args.params} (a = m g l / J = {params.a_gravity:.1f} 1/s^2, a_max {params.a_max:g})")
    if args.method == "firmware":
        from furuta.control.firmware_controller import FirmwareController, FirmwareControllerConfig

        cfg = FirmwareControllerConfig()
        params = replace(params, a_max=cfg.u_max)  # the firmware controller uses up to U_MAX
        policy = FirmwareController(params, cfg, pend_a=args.pend_a)
    else:
        policy = _robustness_module().load_policy(args.method, args.checkpoint, params)
    kick = args.kick_steps if args.kick_steps is not None else (3 if args.method in NEEDS_KICK else 0)
    if kick > 0:
        policy = StartKick(policy, args.kick_accel, kick)
    env = TimingRecorder(make_env(args, params))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "results" / "hardware" / f"{args.method}_{'sim' if args.sim else 'hw'}_{stamp}"

    if args.pause:
        inner_reset = env.reset

        def paused_reset(**kw):
            input(f"trial {len(env.episodes)}: press Enter to home + start (Ctrl-C = E-stop) ")
            return inner_reset(**kw)

        env.reset = paused_reset  # evaluate() calls env.reset(...)

    t0 = time.time()
    try:
        res = evaluate(policy, env, n_episodes=args.trials, seed=args.seed, record=True)
    except KeyboardInterrupt:
        env.unwrapped.estop()
        env.unwrapped.close()
        raise SystemExit("interrupted: E-stop sent (re-centre the arm, then reset clears it)")
    env.close()
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    summary = save_outputs(Path(out), res, env.episodes, config)
    print(f"{args.method} on {'SimTransport' if args.sim else 'hardware'}: "
          f"{summary['n_success']}/{summary['n_episodes']} successes, ttb {summary['ttb_mean']:.2f} s, "
          f"violations {summary['violation_rate']:.2f}, max jitter {summary['jitter_max_ms']:.2f} ms, "
          f"{time.time() - t0:.1f} s wall")
    print(f"wrote {out}/trials.csv, summary.json, trajectories.npz")
    return summary


if __name__ == "__main__":
    main()
