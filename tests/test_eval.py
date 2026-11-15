"""Tests for the shared evaluation harness (furuta.eval)."""

from __future__ import annotations

import csv
import math

import gymnasium as gym
import numpy as np
import pytest

from furuta.eval import (
    EvalResult,
    aggregate_curves,
    balance_metrics,
    evaluate,
    hold_steps,
    interaction_to_threshold,
    mean_std,
    robustness_configs,
    robustness_grid,
    write_rows_csv,
)
from furuta.sim.params import FurutaParams

DT = 0.02
UP = 0.0
DOWN = math.pi - 1e-6  # wrapped hanging angle
HOLD_N = 150  # 3 s / 0.02 s intervals -> 151 samples


def traj(*segments):
    """Build an alpha sequence from (value, count) segments."""
    return np.concatenate([np.full(n, v, dtype=float) for v, n in segments])


# --------------------------------------------------------------------------
# balance_metrics
# --------------------------------------------------------------------------
class TestBalanceMetrics:
    def test_hold_steps(self):
        assert hold_steps(0.02, 3.0) == 150
        assert hold_steps(0.1, 3.0) == 30
        assert hold_steps(0.07, 3.0) == 43  # ceil(42.86)

    def test_never_balanced(self):
        s, t = balance_metrics(traj((DOWN, 501)), DT)
        assert s is False and math.isnan(t)

    def test_empty(self):
        s, t = balance_metrics([], DT)
        assert not s and math.isnan(t)

    def test_balanced_from_start(self):
        s, t = balance_metrics(traj((UP, 501)), DT)
        assert s is True and t == 0.0

    def test_exactly_three_seconds(self):
        # 151 samples = 150 intervals = 3.00 s -> success
        s, t = balance_metrics(traj((DOWN, 10), (UP, HOLD_N + 1), (DOWN, 10)), DT)
        assert s and t == pytest.approx(10 * DT)
        # 150 samples = 2.98 s -> failure
        s, t = balance_metrics(traj((DOWN, 10), (UP, HOLD_N), (DOWN, 10)), DT)
        assert not s and math.isnan(t)

    def test_dips_out_and_back_in(self):
        # 2 s up, one sample out, then a full window: ttb = start of 2nd window
        a = traj((DOWN, 25), (UP, 100), (0.5, 1), (UP, 200))
        s, t = balance_metrics(a, DT)
        assert s and t == pytest.approx((25 + 100 + 1) * DT)

    def test_first_sustained_window_wins(self):
        a = traj((DOWN, 5), (UP, 200), (DOWN, 5), (UP, 200))
        s, t = balance_metrics(a, DT)
        assert s and t == pytest.approx(5 * DT)

    def test_window_at_end_too_short(self):
        a = traj((DOWN, 400), (UP, 101))  # ends after 2 s upright
        s, t = balance_metrics(a, DT)
        assert not s and math.isnan(t)

    def test_window_at_end_just_long_enough(self):
        a = traj((DOWN, 350), (UP, HOLD_N + 1))
        s, t = balance_metrics(a, DT)
        assert s and t == pytest.approx(350 * DT)

    def test_threshold_inclusive_and_symmetric(self):
        thr = math.radians(10.0)
        s, _ = balance_metrics(np.full(151, thr), DT)
        assert s
        s, _ = balance_metrics(np.full(151, -thr), DT)
        assert s
        s, _ = balance_metrics(np.full(151, thr * 1.001), DT)
        assert not s

    def test_unwrapped_angles_are_wrapped(self):
        s, t = balance_metrics(np.full(151, 2 * math.pi + 0.01), DT)
        assert s and t == 0.0

    def test_nan_breaks_window(self):
        a = traj((UP, 100), (np.nan, 1), (UP, 100))
        s, _ = balance_metrics(a, DT)
        assert not s

    def test_other_dt_and_params(self):
        # PILCO rate: 0.1 s -> 31 samples needed
        s, t = balance_metrics(traj((DOWN, 4), (UP, 31)), 0.1)
        assert s and t == pytest.approx(0.4)
        s, _ = balance_metrics(traj((DOWN, 4), (UP, 30)), 0.1)
        assert not s
        # custom threshold / hold
        s, t = balance_metrics(traj((0.3, 3), (0.1, 11)), DT, threshold_deg=6.0, hold_s=0.2)
        assert s and t == pytest.approx(3 * DT)


# --------------------------------------------------------------------------
# interaction_to_threshold / mean_std / aggregate_curves
# --------------------------------------------------------------------------
class TestEfficiencyAndStats:
    def test_interaction_first_crossing(self):
        x = [1000, 2000, 3000, 4000, 5000]
        r = [0.0, 0.5, 0.9, 0.85, 1.0]
        assert interaction_to_threshold(x, r) == 3000.0
        assert interaction_to_threshold(x, r, threshold=0.95) == 5000.0

    def test_interaction_never(self):
        assert math.isnan(interaction_to_threshold([1, 2, 3], [0.1, 0.2, 0.89]))
        assert math.isnan(interaction_to_threshold([], []))

    def test_interaction_float_rates_and_nan(self):
        # 18/20 computed in floating point must count as 0.9
        r = [np.nan, 17 / 20, np.mean([1] * 18 + [0] * 2)]
        assert interaction_to_threshold([10.0, 20.0, 30.0], r) == 30.0

    def test_interaction_validation(self):
        with pytest.raises(ValueError):
            interaction_to_threshold([1, 2], [0.5])
        with pytest.raises(ValueError):
            interaction_to_threshold([2, 1], [0.5, 1.0])

    def test_mean_std_ignores_nan(self):
        m, s, n = mean_std([1.0, np.nan, 3.0, np.inf])
        assert (m, s, n) == (2.0, 1.0, 2)
        m, s, n = mean_std([1.0, 3.0], ddof=1)
        assert m == 2.0 and s == pytest.approx(math.sqrt(2)) and n == 2

    def test_mean_std_empty(self):
        m, s, n = mean_std([np.nan, np.nan])
        assert math.isnan(m) and math.isnan(s) and n == 0
        m, s, n = mean_std([5.0], ddof=1)
        assert m == 5.0 and math.isnan(s) and n == 1

    def test_aggregate_curves(self):
        xs = [[0, 10, 20], [0, 5, 15, 25]]
        ys = [[0, 1, 2], [0, 0.5, 1.5, 2.5]]  # both y = x / 10
        out = aggregate_curves(xs, ys, n_points=5)
        np.testing.assert_allclose(out["x"], [0, 5, 10, 15, 20])
        np.testing.assert_allclose(out["mean"], out["x"] / 10)
        np.testing.assert_allclose(out["std"], 0.0, atol=1e-12)
        assert out["n"].tolist() == [2] * 5

    def test_aggregate_curves_custom_grid_no_extrapolation(self):
        out = aggregate_curves([[0, 10], [0, 20]], [[0, 1], [2, 2]], x_grid=[5, 15])
        assert out["n"].tolist() == [2, 1]
        np.testing.assert_allclose(out["mean"], [(0.5 + 2) / 2, 2.0])


# --------------------------------------------------------------------------
# Fake env following the FurutaEnv contract
# --------------------------------------------------------------------------
class FakeFurutaEnv(gym.Env):
    """Toy env: alpha <- alpha * (1 - |a|), theta += theta_gain * a.

    Initial alpha is random near the bottom (depends on the reset seed), so
    |a| = 1 snaps the pendulum upright on the next step.
    """

    def __init__(self, params=None, max_episode_steps=500, theta_gain=1e-3):
        self.params = params or FurutaParams()
        self.max_episode_steps = max_episode_steps
        self.theta_gain = theta_gain
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (5,), dtype=np.float64)

    def _obs(self):
        return np.array([self.theta, math.sin(self.alpha), math.cos(self.alpha), 0.0, 0.0])

    def _info(self):
        return {
            "alpha": float((self.alpha + math.pi) % (2 * math.pi) - math.pi),
            "theta": self.theta,
            "time": self.t * self.params.dt,
            "state": np.array([self.theta, self.alpha, 0.0, 0.0]),
            "params": self.params,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "params" in options:
            self.params = options["params"]
        self.alpha = math.pi - float(self.np_random.uniform(0.0, 0.05))
        self.theta = 0.0
        self.t = 0
        return self._obs(), self._info()

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
        self.alpha *= 1.0 - abs(a)
        self.theta += self.theta_gain * a
        self.t += 1
        terminated = abs(self.theta) > self.params.theta_limit
        truncated = self.t >= self.max_episode_steps
        reward = math.cos(self.alpha)
        return self._obs(), reward, terminated, truncated and not terminated, self._info()


class ScriptedPolicy:
    """Does nothing for `wait` steps, then snaps upright. Needs reset()."""

    def __init__(self, wait):
        self.wait = wait
        self.k = 0
        self.n_resets = 0

    def reset(self):
        self.k = 0
        self.n_resets += 1

    def act(self, obs):
        a = 1.0 if self.k >= self.wait else 0.0
        self.k += 1
        return np.array([a])


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------
class TestEvaluate:
    def test_act_reset_policy(self):
        pol = ScriptedPolicy(wait=49)
        res = evaluate(pol, FakeFurutaEnv(), n_episodes=4, seed=7)
        assert isinstance(res, EvalResult)
        assert pol.n_resets == 4
        assert res.seeds == [7, 8, 9, 10]
        assert res.success == [True] * 4
        # steps 1..49 do nothing, step 50 snaps -> alpha_50 = 0 -> ttb = 50*dt
        np.testing.assert_allclose(res.time_to_balance, 1.0)
        assert res.lengths == [500] * 4
        assert res.terminated == [False] * 4
        assert res.dt == DT
        s = res.summary()
        assert s["success_rate"] == 1.0 and s["ttb_mean"] == pytest.approx(1.0)
        assert s["ttb_std"] == pytest.approx(0.0) and s["violation_rate"] == 0.0
        assert res.interaction_steps == 2000
        assert res.interaction_seconds == pytest.approx(40.0)

    def test_policy_without_reset_would_fail_later_episodes(self):
        # sanity check that the reset() call matters: a late-snapping policy
        # whose counter is not reset would snap immediately in episode 2
        class NoReset(ScriptedPolicy):
            reset = None

        res = evaluate(NoReset(wait=49), FakeFurutaEnv(), n_episodes=2)
        assert res.time_to_balance[0] == pytest.approx(1.0)
        assert res.time_to_balance[1] == pytest.approx(DT)

    def test_callable_policy_and_failure(self):
        res = evaluate(lambda obs: np.zeros(1), FakeFurutaEnv(), n_episodes=3)
        assert res.success == [False] * 3
        assert all(math.isnan(t) for t in res.time_to_balance)
        assert res.success_rate == 0.0
        assert math.isnan(res.ttb_mean) and math.isnan(res.summary()["ttb_std"])
        assert res.mean_return < -490  # cos(~pi) * 500

        res = evaluate(lambda obs: 1.0, FakeFurutaEnv(), n_episodes=3)  # scalar action ok
        assert res.success_rate == 1.0
        np.testing.assert_allclose(res.time_to_balance, DT)

    def test_mixed_success_rate(self):
        # waits beyond 7 s leave < 3 s of balance in a 10 s episode
        class Alternating(ScriptedPolicy):
            def reset(self):
                super().reset()
                self.wait = 49 if self.n_resets % 2 else 400

        res = evaluate(Alternating(0), FakeFurutaEnv(), n_episodes=4)
        assert res.success == [True, False, True, False]
        assert res.success_rate == 0.5
        assert res.ttb_mean == pytest.approx(1.0)

    def test_reproducible_seeds(self):
        env = FakeFurutaEnv()
        r1 = evaluate(lambda o: np.zeros(1), env, n_episodes=3, seed=3)
        r2 = evaluate(lambda o: np.zeros(1), env, n_episodes=3, seed=3)
        r3 = evaluate(lambda o: np.zeros(1), env, n_episodes=3, seed=4)
        assert r1.returns == r2.returns
        assert len(set(r1.returns)) == 3  # different seeds -> different episodes
        assert r3.returns[:2] == r1.returns[1:]  # episode i uses seed + i

    def test_arm_limit_termination(self):
        env = FakeFurutaEnv(theta_gain=0.1)  # pi exceeded after 32 steps
        res = evaluate(lambda o: np.ones(1), env, n_episodes=2)
        assert res.terminated == [True, True]
        assert res.lengths == [32, 32]
        assert res.violation_rate == 1.0
        assert res.max_abs_theta[0] == pytest.approx(3.2)
        assert res.success == [False, False]  # only ~0.6 s upright

    def test_deterministic_flag_forwarded(self):
        class Stoch:
            def __init__(self):
                self.flags = []

            def act(self, obs, deterministic=False):
                self.flags.append(deterministic)
                return np.ones(1)

        p = Stoch()
        evaluate(p, FakeFurutaEnv(max_episode_steps=5), n_episodes=1)
        assert p.flags == [True] * 5
        p.flags.clear()
        evaluate(p, FakeFurutaEnv(max_episode_steps=5), n_episodes=1, deterministic=False)
        assert p.flags == [False] * 5

    def test_record(self):
        res = evaluate(ScriptedPolicy(3), FakeFurutaEnv(max_episode_steps=20), n_episodes=2,
                       record=True, hold_s=0.2)
        assert len(res.trajectories) == 2
        tr = res.trajectories[0]
        assert tr["obs"].shape == (21, 5)
        assert tr["actions"].shape == (20, 1)
        assert tr["alphas"].shape == (21,) and tr["thetas"].shape == (21,)
        assert tr["rewards"].shape == (20,)
        np.testing.assert_allclose(tr["t"], np.arange(21) * DT)
        assert tr["alphas"][0] > 3.0 and tr["alphas"][4] == 0.0
        assert res.success == [True, True]
        assert evaluate(ScriptedPolicy(3), FakeFurutaEnv(max_episode_steps=5), n_episodes=1).trajectories is None

    def test_dt_from_params_and_override(self):
        env = FakeFurutaEnv(params=FurutaParams(dt=0.1), max_episode_steps=50)
        res = evaluate(ScriptedPolicy(9), env, n_episodes=1)
        assert res.dt == 0.1 and res.time_to_balance[0] == pytest.approx(1.0)
        res = evaluate(ScriptedPolicy(9), env, n_episodes=1, dt=0.02, hold_s=0.5)
        assert res.time_to_balance[0] == pytest.approx(0.2)

    def test_reset_options_forwarded(self):
        p = FurutaParams(dt=0.1)
        env = FakeFurutaEnv(max_episode_steps=50)
        res = evaluate(ScriptedPolicy(0), env, n_episodes=1, reset_options={"params": p})
        assert res.dt == 0.1

    def test_bad_policy(self):
        with pytest.raises(TypeError):
            evaluate(object(), FakeFurutaEnv(), n_episodes=1)


# --------------------------------------------------------------------------
# robustness
# --------------------------------------------------------------------------
class TestRobustness:
    def _run(self, **kw):
        made = []

        def env_fn(params):
            made.append(params)
            return FakeFurutaEnv(params=params, max_episode_steps=200)

        base = FurutaParams()
        rows = robustness_grid(ScriptedPolicy(10), env_fn, base, n_episodes=2, **kw)
        return base, rows, made

    def test_one_at_a_time_rows(self):
        base, rows, made = self._run()
        assert len(rows) == 9 and len(made) == 9
        assert rows[0]["sweep"] == "nominal"
        assert [r["sweep"] for r in rows[1:]] == ["mass"] * 2 + ["length"] * 2 + ["friction"] * 2 + ["delay"] * 2
        # every non-nominal row varies exactly one factor
        for r in rows[1:]:
            off = [k for k in ("mass_scale", "length_scale", "friction_scale") if r[k] != 1.0]
            off += ["delay"] if r["delay"] != base.delay else []
            assert len(off) == 1
        for key in ("success_rate", "ttb_mean", "mean_return", "violation_rate", "n_episodes"):
            assert key in rows[0]
        assert rows[0]["success_rate"] == 1.0 and rows[0]["n_episodes"] == 2

    def test_full_factorial_rows(self):
        _, rows, made = self._run(full_factorial=True)
        assert len(rows) == 81 and len(made) == 81
        combos = {(r["mass_scale"], r["length_scale"], r["friction_scale"], r["delay"]) for r in rows}
        assert len(combos) == 81
        assert all(r["sweep"] == "factorial" for r in rows)

    def test_params_perturbed_correctly(self):
        base, rows, made = self._run(full_factorial=True)
        for r, p in zip(rows, made):
            ms, ls, fs = r["mass_scale"], r["length_scale"], r["friction_scale"]
            assert p.m_p == pytest.approx(base.m_p * ms)
            assert p.L_p == pytest.approx(base.L_p * ls)
            assert p.l_p == pytest.approx(base.l_p * ls)
            assert p.J_p_com == pytest.approx(base.J_p_com * ms * ls**2)
            assert p.b_p == pytest.approx(base.b_p * fs)
            assert p.delay == r["delay"]
            assert p.r_arm == base.r_arm and p.dt == base.dt

    def test_custom_grid_without_nominal(self):
        base = FurutaParams()
        cfgs = robustness_configs(base, mass_scales=(0.5, 2.0), length_scales=(1.0,),
                                  friction_scales=(), delays=(0.0, 0.015))
        assert len(cfgs) == 1 + 2 + 1
        assert cfgs[0] == {"mass_scale": 1.0, "length_scale": 1.0, "friction_scale": 1.0,
                           "delay": 0.0, "sweep": "nominal"}
        full = robustness_configs(base, (0.5, 2.0), (1.0,), (1.0,), (0.0, 0.015), full_factorial=True)
        assert len(full) == 4

    def test_csv_writer(self, tmp_path):
        _, rows, _ = self._run()
        path = tmp_path / "rob.csv"
        write_rows_csv(rows, str(path))
        with open(path) as f:
            back = list(csv.DictReader(f))
        assert len(back) == 9
        assert back[0]["sweep"] == "nominal"
        assert float(back[1]["mass_scale"]) == 0.7
        assert set(rows[0]) == set(back[0])


def test_arm_limit_violation_voids_success():
    """Balancing >= 3 s and then exceeding the arm limit is NOT a success."""
    # |a| = 1 snaps alpha upright at step 1; theta then crosses pi after ~201
    # steps (4 s), i.e. after a valid 3 s balance window.
    env = FakeFurutaEnv(theta_gain=math.pi / 200 + 1e-6)
    res = evaluate(lambda obs: np.array([1.0]), env, n_episodes=2, seed=0)
    assert res.terminated == [True, True]
    assert res.success == [False, False]
    assert all(math.isnan(t) for t in res.time_to_balance)
    assert res.violation_rate == 1.0
