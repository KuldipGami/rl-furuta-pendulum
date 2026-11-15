# Sim-to-Real RL for Furuta Pendulum Swing-Up

CS 4180/5180 project (Fall 2026) — Kuldip Gami (SAC + hardware), Phillip Muvadi (PILCO).
Compares SAC (+ domain randomization), PILCO, and an energy swing-up + LQR baseline.

## Setup

```bash
uv sync            # creates .venv with numpy, scipy, gymnasium, matplotlib, pytest
uv run pytest -q   # run all tests
```

## Layout

```
furuta/
  sim/        params.py (FurutaParams), dynamics.py (FurutaSim, linearize_upright, energy)
  envs/       FurutaEnv (Gymnasium, "Furuta-v0"), DomainRandomization, ActionRepeat
  control/    EnergySwingUpLQR baseline
  agents/     sac/ (Kuldip), pilco/ (Phillip)
  eval/       evaluate(), balance metrics, robustness_grid()
  hardware/   firmware + serial env (later)
scripts/  configs/  results/  paper/  tests/
```

## Conventions (shared contract — change only by agreement)

| Item | Convention |
|---|---|
| State | `[theta, alpha, theta_dot, alpha_dot]`; `alpha = 0` upright, `±pi` hanging |
| Observation | `[theta, sin(alpha), cos(alpha), theta_dot, alpha_dot]` (float32) |
| Action | normalized `[-1, 1]`; physical arm acceleration = `action * a_max` (50 rad/s²) |
| Sign | positive arm acceleration makes an upright pendulum fall toward negative alpha |
| Reward | `(1+cos α)/2 − 0.1 (θ/π)² − 0.01 (a/a_max)²`; `|θ| > π` terminates with −100 |
| Timing | 50 Hz control (dt = 0.02 s), RK4 physics at 1 kHz, 500-step (10 s) episodes |
| PILCO | 0.1 s steps via `ActionRepeat(env, 5)`; evaluated on the same 50 Hz env |
| Success | `|alpha| ≤ 10°` continuously for ≥ 3 s **and** arm never exceeds ±180°; time-to-balance = start of that window |
| Efficiency | interaction (steps **and** seconds) to reach ≥ 90 % success over 20 eval episodes |
| Robustness / DR | pendulum mass, length, friction ±30 %; actuation delay 0–20 ms |

Default physical parameters in `furuta/sim/params.py` are **placeholders** until we
measure the real hardware.
