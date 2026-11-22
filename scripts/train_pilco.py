"""Train PILCO on the Furuta pendulum (swing-up, or upright stabilization).

    uv run python scripts/train_pilco.py --task stabilize --iters 8
    uv run python scripts/train_pilco.py --task swingup --seed 0

Loop (Deisenroth & Rasmussen 2011): random rollout(s) -> repeat {fit GP dynamics
model -> optimize RBF policy on the analytically predicted 5 s rollout ->
run the policy on the (simulated) system and add the data}. Control interval
0.1 s (ActionRepeat(FurutaEnv, 5)); after every iteration the policy is
evaluated with the shared harness on the 50 Hz env with zero-order hold
(20 episodes x 10 s), so success/time-to-balance are comparable with SAC/LQR.

Outputs in results/pilco/<task>/seed<N>/:
    config.json, progress.csv (one row per iteration, incl. interaction seconds),
    policy.pt (best eval success so far), policy_last.pt, gp_last.pt,
    data.npz (all transitions), pred_vs_real_<it>.png (optional, --plot)
Checkpoint format: {"policy_state", "policy_kwargs", "iteration", "summary"}.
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
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from furuta.agents.pilco import (  # noqa: E402
    CostConfig,
    GPModel,
    RBFPolicy,
    ZOHController,
    optimize_policy,
    rollout_cost,
    state_to_gp_input,
    state_to_policy_input,
)
from furuta.envs import ActionRepeat, FurutaEnv  # noqa: E402
from furuta.eval import evaluate  # noqa: E402
from furuta.sim import FurutaParams, wrap_angle  # noqa: E402

DTYPE = torch.float64
EVAL_SEED = 100_000
K_REPEAT = 5  # 0.1 s control interval at 50 Hz
TASKS = {
    # init state, uniform init noise half-width
    "swingup": ((0.0, math.pi, 0.0, 0.0), 0.05),
    "stabilize": ((0.0, 0.0, 0.0, 0.0), 0.1),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=list(TASKS), default="swingup")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=20, help="PILCO iterations (policy rollouts)")
    p.add_argument("--horizon", type=int, default=50, help="planning/rollout horizon in 0.1 s steps")
    p.add_argument("--n-random", type=int, default=1, help="initial random-action rollouts")
    p.add_argument("--n-basis", type=int, default=50)
    p.add_argument("--max-data", type=int, default=600, help="cap on GP training points")
    p.add_argument("--gp-iters", type=int, default=300)
    p.add_argument("--policy-iters", type=int, default=150)
    p.add_argument("--restarts", type=int, default=0,
                   help="extra policy optimizations from fresh random inits per iteration; "
                        "keep the lowest predicted cost (escapes local optima)")
    p.add_argument("--cost-width", type=float, default=0.5)
    p.add_argument("--w-theta", type=float, default=0.5, help="arm-position weight in the cost")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--stop-at-success", type=float, default=None)
    p.add_argument("--plot", action="store_true", help="save predicted-vs-real rollout plots")
    p.add_argument("--init-data", type=Path, nargs="*", default=[],
                   help="data.npz files from earlier runs to seed the GP dataset (their transitions "
                        "count toward interaction_s, so efficiency numbers stay honest)")
    p.add_argument("--init-policy", type=Path, default=None, help="warm-start policy checkpoint (policy*.pt)")
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/resume.pt (written after every iteration)")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def run_rollout(env, act_fn, horizon, seed):
    """One rollout at 0.1 s steps. Returns GP inputs X, targets Y, states, actions, terminated."""
    obs, info = env.reset(seed=seed)
    s = np.asarray(info["state"], float)
    X, Y, states, actions = [], [], [s], []
    terminated = False
    for _ in range(horizon):
        u = float(np.clip(act_fn(s), -1.0, 1.0))
        obs, _, term, trunc, info = env.step(np.array([u], np.float32))
        s2 = np.asarray(info["state"], float)
        if info.get("n_steps", K_REPEAT) == K_REPEAT:  # drop a partial (terminated) 0.1 s step
            d = s2 - s
            d[1] = float(wrap_angle(d[1]))
            X.append(state_to_gp_input(s, u))
            Y.append(d)
        states.append(s2)
        actions.append(u)
        s = s2
        if term or trunc:
            terminated = bool(term)
            break
    return np.array(X), np.array(Y), np.array(states), np.array(actions), terminated


def real_cost(states, cost: CostConfig):
    target, W = cost.tensors()
    W, target = W.numpy(), target.numpy()
    out = []
    for s in states[1:]:
        z = np.array([s[0], math.sin(s[1]), math.cos(s[1])]) - target
        out.append(1.0 - math.exp(-0.5 * z @ W @ z))
    return np.array(out)


def select_data(X, Y, max_data, n_last, rng):
    """Keep the most recent rollout entirely plus a random subset of older data."""
    n = len(X)
    if n <= max_data:
        return X, Y
    keep_last = np.arange(n - n_last, n)
    older = rng.choice(n - n_last, size=max_data - n_last, replace=False)
    idx = np.sort(np.concatenate([older, keep_last]))
    return X[idx], Y[idx]


def save_policy(path, policy, kwargs, iteration, summary):
    torch.save({"policy_state": policy.state_dict(), "policy_kwargs": kwargs,
                "iteration": iteration, "summary": summary}, path)


def plot_pred_vs_real(path, traj, states):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["theta", "alpha", "theta_dot", "alpha_dot"]
    t = np.arange(1, len(traj) + 1) * 0.1
    fig, axes = plt.subplots(4, 1, figsize=(7, 8), sharex=True)
    for i, ax in enumerate(axes):
        m = np.array([tr[0][i].item() for tr in traj])
        sd = np.sqrt(np.array([max(tr[1][i, i].item(), 0.0) for tr in traj]))
        ax.plot(t, m, label="predicted mean")
        ax.fill_between(t, m - 2 * sd, m + 2 * sd, alpha=0.25, label="±2 sd")
        real = states[1:, i].copy()
        if i == 1:  # unwrap real alpha to follow the (unwrapped) prediction
            real = np.unwrap(states[:, 1])[1:]
        ax.plot(np.arange(1, len(real) + 1) * 0.1, real, "k--", label="real")
        ax.set_ylabel(names[i])
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _exit_on_signal(signum, frame):
    # PILCO iterations take minutes, so exit immediately; resume.pt from the last
    # completed iteration is intact (it is written atomically).
    print(f"received signal {signum}; exiting (resume with --resume)", flush=True)
    sys.exit(143)


def save_resume(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main(argv=None):
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = args.out or ROOT / "results" / "pilco" / args.task / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        vars(args), indent=2, default=str))

    params = FurutaParams()
    init_state, noise = TASKS[args.task]
    env = ActionRepeat(FurutaEnv(params, init_noise=noise, init_state=init_state,
                                 max_episode_steps=args.horizon * K_REPEAT), K_REPEAT)
    eval_env = FurutaEnv(params, init_noise=noise, init_state=init_state)  # 10 s, 50 Hz

    m0 = torch.tensor(init_state, dtype=DTYPE)
    S0 = torch.eye(4, dtype=DTYPE) * (noise**2 / 3.0)  # variance of U(-noise, noise)
    cost = CostConfig(width=args.cost_width, w_theta=args.w_theta)
    z0 = state_to_policy_input(np.array(init_state))
    policy_kwargs = {"n_basis": args.n_basis, "umax": 1.0, "init_mean": z0.tolist(),
                     "init_cov": (np.eye(5) * 0.1).tolist(), "seed": args.seed}
    policy = RBFPolicy(**policy_kwargs)
    if args.init_policy is not None:
        ck = torch.load(args.init_policy, weights_only=False)
        policy_kwargs = ck["policy_kwargs"]
        policy = RBFPolicy(**policy_kwargs)
        policy.load_state_dict(ck["policy_state"])
        print(f"warm-started policy from {args.init_policy}")
    gp = GPModel(input_dim=6, output_dim=4)

    resume_path = out / "resume.pt"
    resuming = args.resume and resume_path.exists()
    Xs, Ys = [], []
    n_transitions = 0
    start_it, best_key, wall_offset = 1, (-math.inf, -math.inf), 0.0
    if resuming:
        ck = torch.load(resume_path, weights_only=False)
        Xs, Ys, n_transitions = ck["Xs"], ck["Ys"], ck["n_transitions"]
        policy_kwargs = ck["policy_kwargs"]
        policy = RBFPolicy(**policy_kwargs)
        policy.load_state_dict(ck["policy_state"])
        gp.log_ell, gp.log_sf, gp.log_sn = ck["gp"]
        gp._initialized = True
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        start_it, best_key, wall_offset = ck["iteration"] + 1, tuple(ck["best_key"]), ck["wall_s"]
        print(f"resumed from {resume_path} after iteration {ck['iteration']}", flush=True)

    # Initial random rollouts (skipped when resuming).
    for f in ([] if resuming else args.init_data):
        d = np.load(f)
        Xs.append(d["X"])
        Ys.append(d["Y"])
        n_transitions += len(d["X"])
        print(f"seeded {len(d['X'])} transitions from {f}")
    for j in range(0 if resuming else args.n_random):
        X, Y, states, _, _ = run_rollout(env, lambda s: rng.uniform(-1, 1), args.horizon, seed=args.seed * 1000 + j)
        Xs.append(X)
        Ys.append(Y)
        n_transitions += len(X)

    prog_f = open(out / "progress.csv", "a" if resuming else "w", newline="")
    prog = csv.DictWriter(prog_f, fieldnames=[
        "iteration", "rollouts", "interaction_s", "gp_points", "gp_nlml", "J_pred", "J_real",
        "rollout_terminated", "success_rate", "ttb_mean", "mean_return", "violation_rate",
        "opt_evals", "wall_s"])
    if not resuming:
        prog.writeheader()
    t0 = time.time() - wall_offset

    for it in range(start_it, args.iters + 1):
        X_all, Y_all = np.concatenate(Xs), np.concatenate(Ys)
        Xg, Yg = select_data(X_all, Y_all, args.max_data, len(Xs[-1]), rng)
        nlml = gp.fit(Xg, Yg, iters=args.gp_iters)
        J_pred, n_evals = optimize_policy(policy, gp, m0, S0, args.horizon, cost, max_iter=args.policy_iters)
        for r in range(args.restarts):
            cand_kwargs = {**policy_kwargs, "seed": int(rng.integers(1 << 30))}
            cand = RBFPolicy(**cand_kwargs)
            J_c, n_c = optimize_policy(cand, gp, m0, S0, args.horizon, cost, max_iter=args.policy_iters)
            n_evals += n_c
            if J_c < J_pred:
                print(f"  restart {r + 1}: J_pred {J_c:.2f} < {J_pred:.2f}, switching policy", flush=True)
                policy.load_state_dict(cand.state_dict())
                J_pred = J_c

        # Apply the policy to the system (one more rollout of data).
        X, Y, states, actions, term = run_rollout(env, policy.act_state, args.horizon,
                                                  seed=args.seed * 1000 + args.n_random + it)
        Xs.append(X)
        Ys.append(Y)
        n_transitions += len(X)
        J_real = float(real_cost(states, cost).sum())

        if args.plot:
            with torch.no_grad():
                _, traj = rollout_cost(m0, S0, policy, gp, args.horizon, cost, return_traj=True)
            plot_pred_vs_real(out / f"pred_vs_real_{it:02d}.png", traj, states)

        res = evaluate(ZOHController(policy, K_REPEAT), eval_env, n_episodes=args.eval_episodes,
                       seed=EVAL_SEED).summary()
        row = {"iteration": it, "rollouts": args.n_random + it, "interaction_s": round(n_transitions * 0.1, 1),
               "gp_points": len(Xg), "gp_nlml": round(nlml, 4), "J_pred": round(J_pred, 3),
               "J_real": round(J_real, 3), "rollout_terminated": int(term),
               "success_rate": res["success_rate"], "ttb_mean": res["ttb_mean"],
               "mean_return": res["mean_return"], "violation_rate": res["violation_rate"],
               "opt_evals": n_evals, "wall_s": round(time.time() - t0, 1)}
        prog.writerow(row)
        prog_f.flush()
        print(f"[pilco {args.task} s{args.seed}] it {it:2d}  data {row['interaction_s']:5.1f}s  "
              f"J_pred {J_pred:6.2f}  J_real {J_real:6.2f}  success {res['success_rate']:.2f}  "
              f"ttb {res['ttb_mean']:.2f}  viol {res['violation_rate']:.2f}  "
              f"({n_evals} evals, {row['wall_s']:.0f}s)", flush=True)

        save_policy(out / "policy_last.pt", policy, policy_kwargs, it, res)
        key = (res["success_rate"], res["mean_return"])
        if key > best_key:
            best_key = key
            save_policy(out / "policy.pt", policy, policy_kwargs, it, res)
        torch.save({"log_ell": gp.log_ell, "log_sf": gp.log_sf, "log_sn": gp.log_sn,
                    "X": gp.X, "Y": gp.Y}, out / "gp_last.pt")
        np.savez(out / "data.npz", X=np.concatenate(Xs), Y=np.concatenate(Ys))  # incl. latest rollout
        save_resume(resume_path, Xs=Xs, Ys=Ys, n_transitions=n_transitions, iteration=it,
                    policy_kwargs=policy_kwargs, policy_state=policy.state_dict(),
                    gp=(gp.log_ell, gp.log_sf, gp.log_sn), np_rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), best_key=best_key, wall_s=time.time() - t0)
        if args.stop_at_success is not None and res["success_rate"] >= args.stop_at_success:
            print(f"reached success {res['success_rate']:.2f}; stopping")
            break

    prog_f.close()
    print(f"done: {out}")


if __name__ == "__main__":
    main()
