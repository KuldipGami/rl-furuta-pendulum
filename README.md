# Sim-to-Real RL for Furuta Pendulum Swing-Up

CS 4180/5180 project (Fall 2026). Compares Soft Actor-Critic (with and without domain
randomization), PILCO, and an energy swing-up + LQR baseline on a simulated rotary
inverted (Furuta) pendulum, with a hardware path for sim-to-real tests.

## Setup

```bash
uv sync            # .venv with numpy, scipy, gymnasium, matplotlib, torch (CPU), pytest
uv run pytest -q   # full test suite
```

Hardware only: `uv add pyserial` (see `hardware/README.md`).

## Layout

```
furuta/
  sim/        FurutaParams, FurutaSim (RK4 @ 1 kHz, delay, accel/speed limits), linearize_upright
  envs/       FurutaEnv ("Furuta-v0"), DomainRandomization, ActionRepeat
  control/    EnergySwingUpLQR baseline (with adaptive energy-target correction)
  agents/     sac/ (PyTorch SAC), pilco/ (GP dynamics, analytic moment matching, RBF policy)
  eval/       evaluate(), balance metrics, robustness_grid()
  hardware/   serial protocol, transports (serial + simulated MCU), HardwareFurutaEnv
hardware/firmware/   microcontroller sketch (step/dir stepper + quadrature encoder)
scripts/    training, evaluation, tables, rendering (below)
results/    logs, checkpoints, CSVs, figures, videos
paper/      LaTeX draft (main.tex, refs.bib, generated tables/)
```

## Experiment dashboard

A local web GUI to start, pause, continue, stop and resume experiments, with live
progress (percent, ETA, success rate, mini learning curve, log tail) and CPU, memory and disk use.

```bash
uv run python -m dashboard.server        # then open http://127.0.0.1:8765
```

- Jobs are defined in `dashboard/jobs.py`. The browser can only start jobs listed there.
  Add an experiment by adding a `Job`, then reload the page.
- Jobs run detached: closing the dashboard (or the browser) does not stop them, and
  reopening it shows their live state again. Logs: `results/jobs/logs/<id>.log`.
- **Pause / Continue** freezes a job in memory (SIGSTOP/SIGCONT).
- **Stop** sends SIGTERM. SAC saves `resume.pt` immediately, and PILCO keeps the state of its
  last finished iteration. **Resume** restarts the job with `--resume`.
- After a reboot, jobs show as *interrupted*; use **Resume** to continue them.
- "Other project processes" lists training scripts started by hand, so they can be paused or stopped too.

## Reproducing the results

| Step | Command |
|---|---|
| Baseline feasibility check | `uv run python scripts/check_baseline.py` |
| SAC, no DR (5 seeds × 300k) | `STEPS=300000 bash scripts/run_sac_sweep.sh` (or `train_sac.py --seed N`) |
| SAC + DR (1M steps) | `uv run python scripts/train_sac.py --seed N --dr --total-steps 1000000` |
| SAC + DR + velocity penalty | add `--vel-penalty 0.01 --tag furuta_dr_vp01` |
| Resume / extend a SAC run | same command plus `--resume` (state saved every 25k steps) |
| PILCO stabilization | `uv run python scripts/train_pilco.py --task stabilize --seed N --horizon 30 --restarts 2` |
| PILCO swing-up | `uv run python scripts/train_pilco.py --task swingup --seed N --restarts 2` |
| SAC learning curves | `uv run python scripts/plot_sac.py --tags furuta furuta_dr furuta_dr_vp01` |
| Robustness sweep | `uv run python scripts/robustness_eval.py` (`--full-factorial` for all 81 configs) |
| Paper tables + number macros | `uv run python scripts/make_tables.py` |
| Videos | `uv run python scripts/render_policy.py --all` |
| Paper PDF | `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` (or Overleaf) |

Long runs are CPU-bound (small networks: a GPU gave no speedup). Use one torch thread
per run and run seeds in parallel.

## Conventions

| Item | Convention |
|---|---|
| State | `[theta, alpha, theta_dot, alpha_dot]`; `alpha = 0` upright, `±pi` hanging |
| Observation | `[theta, sin(alpha), cos(alpha), theta_dot, alpha_dot]` (float32) |
| Action | normalized `[-1, 1]`; physical arm acceleration = `action * a_max` (50 rad/s²) |
| Sign | positive arm acceleration makes an upright pendulum fall toward negative alpha |
| Reward | `(1+cos α)/2 − 0.1 (θ/π)² − 0.01 (a/a_max)²`; `|θ| > π` terminates with −100 |
| Optional reward term | `--vel-penalty w`: `− w · max(cos α, 0) · α̇²` (training only; not in the proposal) |
| Timing | 50 Hz control (dt = 0.02 s), RK4 physics at 1 kHz, 500-step (10 s) episodes |
| PILCO | 0.1 s steps via `ActionRepeat(env, 5)`; evaluated on the same 50 Hz env with zero-order hold |
| Success | `|alpha| ≤ 10°` continuously for ≥ 3 s **and** arm never exceeds ±180°; time-to-balance = start of that window |
| Efficiency | interaction (steps **and** seconds) to reach ≥ 90 % success over 20 eval episodes |
| Evaluation | 20 episodes, fixed seeds, nominal parameters; robustness uses the same seeds per config |
| Robustness / DR | pendulum mass, length, friction ±30 %; actuation delay 0–20 ms |

Default physical parameters in `furuta/sim/params.py` are **placeholders** until the real
hardware is measured (`scripts/sysid.py`). In this model the pendulum mass cancels out of
the dynamics (it only rescales friction), so pendulum length and delay are the
perturbations that matter.

## Implementation notes

- **PILCO GP signal-to-noise cap:** noise std is forced ≥ signal std / 100. With noiseless
  simulator data the fitted noise otherwise collapses, the kernel matrix becomes
  ill-conditioned, and the moment-matched cost is too noisy to optimize.
- **PILCO arm weight:** the saturating cost includes `w_theta = 0.5` on arm angle; with a
  small weight the arm drifts past ±180° after the planning horizon.
- **SAC plateau:** with the proposal's reward SAC first learns to spin the pendulum through
  the top (~200k steps) before learning to balance; the optional velocity penalty shortens
  this and improves robustness to length changes.
