"""Train SAC on the Furuta pendulum (optionally with domain randomization).

Examples
--------
    # Sanity check on Gymnasium's Pendulum-v1 (should reach ~ -150 return in ~20k steps)
    uv run python scripts/train_sac.py --env pendulum --total-steps 30000 --eval-every 5000

    # Furuta, nominal params / with domain randomization
    uv run python scripts/train_sac.py --seed 0
    uv run python scripts/train_sac.py --seed 0 --dr

Outputs (in --out, default results/sac/<furuta|furuta_dr|pendulum>/seed<N>/):
    config.json        all arguments + SAC config
    progress.csv       one row per evaluation (steps, env seconds, success rate, ...)
    train_episodes.csv one row per training episode
    best.pt, final.pt  checkpoints (best = highest eval success rate, then return)
    resume.pt          full training state (agent + optimizers + replay buffer + RNG),
                       written every --checkpoint-every steps

Resuming / extending: re-run the same command with --resume (optionally a larger
--total-steps). Training continues from resume.pt; the interrupted episode is
discarded and a fresh one starts.

Evaluation is always on the NOMINAL (non-randomized) env with fixed seeds, so
learning curves are comparable across runs; robustness is evaluated separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from furuta.agents.sac import ReplayBuffer, SACAgent, SACConfig  # noqa: E402
from furuta.envs import DomainRandomization, FurutaEnv  # noqa: E402
from furuta.eval import evaluate  # noqa: E402
from furuta.sim import load_params  # noqa: E402

EVAL_SEED = 100_000  # fixed evaluation seeds, disjoint from training seeds


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["furuta", "pendulum"], default="furuta")
    p.add_argument("--dr", action="store_true", help="domain randomization (furuta only)")
    p.add_argument("--dr-scale", type=float, default=0.3, help="+/- fraction for mass/length/friction")
    p.add_argument("--dr-delay", type=float, default=0.02, help="max actuation delay [s]")
    p.add_argument("--dr-friction", type=float, default=None,
                   help="+/- fraction for friction (default: --dr-scale)")
    p.add_argument("--params", type=Path, default=None,
                   help="FurutaParams JSON (e.g. configs/hardware.json); default: simulation defaults")
    p.add_argument("--vel-penalty", type=float, default=0.0,
                   help="training-only upright velocity penalty (0 = proposal reward)")
    p.add_argument("--tag", default=None, help="results subfolder name (default from env/dr)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=300_000)
    p.add_argument("--start-steps", type=int, default=5_000, help="uniform-random actions before learning")
    p.add_argument("--update-after", type=int, default=1_000)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads (1 = run many seeds in parallel)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--stop-at-success", type=float, default=None,
                   help="stop early once eval success rate >= this (default: run to total-steps)")
    p.add_argument("--checkpoint-every", type=int, default=25_000,
                   help="write resume.pt every N steps (0 = never)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/resume.pt if present")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def make_envs(args):
    if args.env == "pendulum":
        return gym.make("Pendulum-v1"), gym.make("Pendulum-v1"), 0.05
    params = load_params(args.params)
    env = FurutaEnv(params, upright_vel_penalty=args.vel_penalty)
    if args.dr:
        s = args.dr_scale
        f = s if args.dr_friction is None else args.dr_friction
        env = DomainRandomization(env, mass=s, length=s, friction=f, delay=(0.0, args.dr_delay),
                                  base_params=params)
    return env, FurutaEnv(params), params.dt


def eval_pendulum(agent, env, n, seed):
    rets = []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(agent.act(obs) * 2.0)  # Pendulum torque in [-2, 2]
            ret += r
            done = term or trunc
        rets.append(ret)
    return {"success_rate": float("nan"), "mean_return": float(np.mean(rets)),
            "std_return": float(np.std(rets)), "ttb_mean": float("nan"), "violation_rate": float("nan")}


def save_resume(path: Path, agent, buf, rng, step, n_episodes, best_key, wall_s):
    tmp = path.with_suffix(".tmp")
    torch.save({"agent": agent.training_state(), "buffer": buf.state_dict(),
                "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "step": step, "n_episodes": n_episodes, "best_key": best_key, "wall_s": wall_s}, tmp)
    os.replace(tmp, path)  # atomic: never leaves a half-written checkpoint


_STOP = {"requested": False}


def _request_stop(signum, frame):
    _STOP["requested"] = True  # handled at the next step: save resume.pt, then exit


def main(argv=None):
    args = parse_args(argv)
    _STOP["requested"] = False
    signal.signal(signal.SIGTERM, _request_stop)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tag = args.tag or ("pendulum" if args.env == "pendulum" else ("furuta_dr" if args.dr else "furuta"))
    out = args.out or ROOT / "results" / "sac" / tag / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    env, eval_env, dt = make_envs(args)
    act_scale = 2.0 if args.env == "pendulum" else 1.0
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    cfg = SACConfig(hidden=tuple(args.hidden), gamma=args.gamma, tau=args.tau, lr_actor=args.lr,
                    lr_critic=args.lr, lr_alpha=args.lr, batch_size=args.batch_size)
    agent = SACAgent(obs_dim, act_dim, cfg, device=args.device)
    buf = ReplayBuffer(obs_dim, act_dim, min(args.buffer_size, args.total_steps))
    start_step, n_episodes, best_key, wall_offset = 1, 0, (-math.inf, -math.inf), 0.0
    resume_path = out / "resume.pt"
    resuming = args.resume and resume_path.exists()
    if resuming:
        ck = torch.load(resume_path, map_location=args.device, weights_only=False)
        agent.load_training_state(ck["agent"])
        buf.load_state_dict(ck["buffer"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        start_step, n_episodes = ck["step"] + 1, ck["n_episodes"]
        best_key, wall_offset = tuple(ck["best_key"]), ck["wall_s"]
        print(f"resumed from {resume_path} at step {ck['step']} (buffer {len(buf)})", flush=True)
    (out / ("config_resume.json" if resuming else "config.json")).write_text(json.dumps(
        {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         "sac": asdict(cfg), "dt": dt, "tag": tag}, indent=2))
    if args.env == "furuta":  # the exact model the policy was trained on (needed to evaluate/deploy it)
        (out / "params.json").write_text(json.dumps(load_params(args.params).to_dict(), indent=2))

    mode = "a" if resuming else "w"
    prog_f = open(out / "progress.csv", mode, newline="")
    prog = csv.DictWriter(prog_f, fieldnames=[
        "step", "env_seconds", "episodes", "success_rate", "ttb_mean", "mean_return", "std_return",
        "violation_rate", "alpha", "critic_loss", "actor_loss", "q_mean", "entropy", "wall_s"])
    if not resuming:
        prog.writeheader()
    ep_f = open(out / "train_episodes.csv", mode, newline="")
    ep_log = csv.writer(ep_f)
    if not resuming:
        ep_log.writerow(["step", "return", "length", "terminated"])

    # A resumed run starts a fresh episode with a seed derived from the step.
    obs, _ = env.reset(seed=args.seed if not resuming else args.seed * 1_000_003 + start_step)
    env.action_space.seed(args.seed)
    ep_ret, ep_len = 0.0, 0
    last_stats: dict[str, float] = {}
    t0 = time.time() - wall_offset

    for step in range(start_step, args.total_steps + 1):
        if step <= args.start_steps:
            a = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            a = agent.act(obs, deterministic=False)
        obs2, r, term, trunc, _ = env.step(a * act_scale)
        buf.add(obs, a, r, obs2, term)
        obs, ep_ret, ep_len = obs2, ep_ret + r, ep_len + 1
        if term or trunc:
            n_episodes += 1
            ep_log.writerow([step, f"{ep_ret:.3f}", ep_len, int(term)])
            obs, _ = env.reset()
            ep_ret, ep_len = 0.0, 0

        if step >= args.update_after:
            for _ in range(args.updates_per_step):
                last_stats = agent.update(buf.sample(cfg.batch_size, rng, agent.device))

        if step % args.eval_every == 0 or step == args.total_steps:
            if args.env == "pendulum":
                s = eval_pendulum(agent, eval_env, args.eval_episodes, EVAL_SEED)
            else:
                s = evaluate(agent, eval_env, n_episodes=args.eval_episodes, seed=EVAL_SEED).summary()
            row = {"step": step, "env_seconds": round(step * dt, 2), "episodes": n_episodes,
                   **{k: s[k] for k in ("success_rate", "ttb_mean", "mean_return", "std_return",
                                        "violation_rate")},
                   **{k: last_stats.get(k, float("nan"))
                      for k in ("alpha", "critic_loss", "actor_loss", "q_mean", "entropy")},
                   "wall_s": round(time.time() - t0, 1)}
            prog.writerow(row)
            prog_f.flush()
            ep_f.flush()
            sr = s["success_rate"]
            key = (sr if not math.isnan(sr) else 0.0, s["mean_return"])
            if key > best_key:
                best_key = key
                agent.save(out / "best.pt")
            print(f"[{tag} s{args.seed}] step {step:>7d}  success {sr:5.2f}  return {s['mean_return']:8.2f}"
                  f"  ttb {s['ttb_mean']:5.2f}  viol {s['violation_rate']:4.2f}"
                  f"  alpha {row['alpha']:.3f}  {row['wall_s']:.0f}s", flush=True)
            if args.stop_at_success is not None and not math.isnan(sr) and sr >= args.stop_at_success:
                print(f"reached success {sr:.2f} >= {args.stop_at_success}; stopping")
                save_resume(resume_path, agent, buf, rng, step, n_episodes, best_key, time.time() - t0)
                break

        if args.checkpoint_every and (step % args.checkpoint_every == 0 or step == args.total_steps):
            save_resume(resume_path, agent, buf, rng, step, n_episodes, best_key, time.time() - t0)

        if _STOP["requested"]:
            save_resume(resume_path, agent, buf, rng, step, n_episodes, best_key, time.time() - t0)
            prog_f.close()
            ep_f.close()
            print(f"stopped by signal at step {step}; resume.pt saved (continue with --resume)", flush=True)
            sys.exit(143)

    agent.save(out / "final.pt")
    prog_f.close()
    ep_f.close()
    print(f"done: {out}")


if __name__ == "__main__":
    main()
