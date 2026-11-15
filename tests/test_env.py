import math

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import furuta.envs  # noqa: F401  (registers Furuta-v0)
from furuta.envs import ActionRepeat, DomainRandomization, FurutaEnv
from furuta.envs.furuta_env import compute_reward
from furuta.sim.params import FurutaParams

UPRIGHT = [0.0, 0.0, 0.0, 0.0]
HANGING = [0.0, math.pi, 0.0, 0.0]
NEAR_LIMIT = [math.pi - 0.05, math.pi, 10.0, 0.0]  # arm about to exceed +pi


def test_check_env():
    check_env(FurutaEnv(), skip_render_check=True)


def test_spaces_and_obs_layout():
    env = FurutaEnv()
    assert env.action_space.shape == (1,) and env.action_space.dtype == np.float32
    assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
    assert env.observation_space.shape == (5,) and env.observation_space.dtype == np.float32
    state = [0.3, 2.0, -1.5, 4.0]
    obs, info = env.reset(options={"state": state})
    assert obs.dtype == np.float32 and obs.shape == (5,)
    expected = [0.3, math.sin(2.0), math.cos(2.0), -1.5, 4.0]
    np.testing.assert_allclose(obs, expected, rtol=1e-6)
    assert env.observation_space.contains(obs)
    for key in ("state", "theta", "alpha", "time", "applied_action", "params"):
        assert key in info
    assert info["time"] == 0.0 and info["applied_action"] == 0.0


def test_default_reset_near_hanging():
    env = FurutaEnv(init_noise=0.05)
    for s in range(5):
        _, info = env.reset(seed=s)
        dev = info["state"] - np.array([0.0, -math.pi, 0.0, 0.0])
        dev[1] = (dev[1] + math.pi) % (2 * math.pi) - math.pi  # alpha wraps at pi
        assert np.all(np.abs(dev) <= 0.05 + 1e-12)


def test_info_alpha_wrapped():
    env = FurutaEnv()
    _, info = env.reset(options={"state": [0.0, 3 * math.pi + 0.1, 0, 0]})
    assert -math.pi <= info["alpha"] < math.pi
    assert info["alpha"] == pytest.approx(-math.pi + 0.1)
    assert info["state"][1] == info["alpha"]


def test_reward_values():
    env = FurutaEnv()
    env.reset(options={"state": UPRIGHT})
    _, r, term, trunc, _ = env.step(np.zeros(1, dtype=np.float32))
    assert r == pytest.approx(1.0) and not term and not trunc

    env.reset(options={"state": HANGING})
    _, r, *_ = env.step(np.zeros(1))
    assert r == pytest.approx(0.0, abs=1e-12)

    # theta penalty: upright equilibrium with the arm at pi/2 stays put
    env.reset(options={"state": [math.pi / 2, 0.0, 0.0, 0.0]})
    _, r, *_ = env.step(np.zeros(1))
    assert r == pytest.approx(1.0 - 0.1 * 0.25)

    # action penalty (and clipping of out-of-range actions)
    for a in (1.0, 2.0):
        env.reset(options={"state": UPRIGHT})
        _, r, _, _, info = env.step(np.array([a], dtype=np.float32))
        assert r == pytest.approx(compute_reward(info["theta"], info["alpha"], 1.0))
        assert r == pytest.approx(0.99, abs=1e-3)
        assert info["applied_action"] == pytest.approx(env.params.a_max)


def test_termination_penalty():
    env = FurutaEnv()
    env.reset(options={"state": NEAR_LIMIT})
    for _ in range(10):
        _, r, term, trunc, info = env.step(np.ones(1))
        if term:
            break
    assert term and not trunc
    assert abs(info["theta"]) > env.params.theta_limit
    assert r == pytest.approx(compute_reward(info["theta"], info["alpha"], 1.0) - 100.0)


def test_truncation_at_500():
    env = FurutaEnv()
    env.reset(options={"state": HANGING})
    for i in range(500):
        _, _, term, trunc, info = env.step(np.zeros(1))
        assert not term
        assert trunc == (i == 499)
    assert info["time"] == pytest.approx(10.0)


def test_reset_options_params_and_set_params():
    env = FurutaEnv()
    heavy = FurutaParams().perturbed(mass_scale=1.2)
    _, info = env.reset(options={"params": heavy})
    assert info["params"] == heavy and env.sim.params == heavy
    env.reset()  # options["params"] persists
    assert env.sim.params == heavy

    light = FurutaParams().perturbed(mass_scale=0.8)
    env.set_params(light)
    assert env.params == light
    assert env.sim.params == heavy  # only at next reset
    _, info = env.reset()
    assert info["params"] == light


def test_seeding_reproducible():
    def rollout(seed):
        env = FurutaEnv()
        obs, _ = env.reset(seed=seed)
        out = [obs]
        for _ in range(5):
            out.append(env.step(np.array([0.5], dtype=np.float32))[0])
        return np.array(out)

    np.testing.assert_array_equal(rollout(3), rollout(3))
    assert not np.array_equal(rollout(3), rollout(4))


def test_domain_randomization_ranges_and_effect():
    base = FurutaParams()
    env = DomainRandomization(FurutaEnv(base), mass=0.3, length=0.3, friction=0.3, delay=(0.0, 0.02))
    _, info = env.reset(seed=0)
    seen = set()
    for i in range(30):
        if i:
            _, info = env.reset()
        dr = info["dr"]
        for k in ("mass_scale", "length_scale", "friction_scale"):
            assert 0.7 <= dr[k] <= 1.3
        assert 0.0 <= dr["delay"] <= 0.02
        steps = dr["delay"] / base.dt_sim
        assert steps == pytest.approx(round(steps))
        p = env.unwrapped.sim.params
        assert p == info["params"]
        assert p.m_p == pytest.approx(base.m_p * dr["mass_scale"])
        assert p.L_p == pytest.approx(base.L_p * dr["length_scale"])
        assert p.b_p == pytest.approx(base.b_p * dr["friction_scale"])
        assert p.delay == dr["delay"]
        seen.add(p.m_p)
    assert len(seen) > 1


def test_domain_randomization_reproducible():
    def run(seed):
        env = DomainRandomization(FurutaEnv())
        drs, obs = [], []
        for i in range(3):
            o, info = env.reset(seed=seed if i == 0 else None)
            drs.append(info["dr"])
            obs.append(env.step(np.array([0.3]))[0])
        return drs, np.array(obs)

    d1, o1 = run(7)
    d2, o2 = run(7)
    d3, _ = run(8)
    assert d1 == d2 and d1 != d3
    np.testing.assert_array_equal(o1, o2)


def test_domain_randomization_delay_applied():
    env = DomainRandomization(FurutaEnv(), mass=0, length=0, friction=0, delay=(0.01, 0.01))
    _, info = env.reset(seed=0, options={"state": UPRIGHT})
    assert info["dr"]["delay"] == pytest.approx(0.01)
    _, _, _, _, info = env.step(np.ones(1))  # 20 ms step, 10 ms delay -> active by end
    assert info["applied_action"] == pytest.approx(env.unwrapped.params.a_max)
    assert info["state"][2] == pytest.approx(0.01 * env.unwrapped.params.a_max, rel=1e-6)


def test_action_repeat_sums_rewards():
    k = 5
    env = ActionRepeat(FurutaEnv(), k)
    ref = FurutaEnv()
    s = [0.1, math.pi - 0.2, 0.0, 0.0]
    env.reset(options={"state": s})
    ref.reset(options={"state": s})
    a = np.array([0.4], dtype=np.float32)
    obs, r, term, trunc, info = env.step(a)
    total = 0.0
    for _ in range(k):
        ref_obs, rr, *_ = ref.step(a)
        total += rr
    assert info["n_steps"] == k
    assert r == pytest.approx(total)
    np.testing.assert_array_equal(obs, ref_obs)
    assert info["time"] == pytest.approx(k * 0.02)


def test_action_repeat_early_termination():
    env = ActionRepeat(FurutaEnv(), 50)
    env.reset(options={"state": NEAR_LIMIT})
    _, r, term, _, info = env.step(np.ones(1))
    assert term and info["n_steps"] < 50
    assert r < -90

    env = ActionRepeat(FurutaEnv(max_episode_steps=12), 5)
    env.reset(options={"state": HANGING})
    ns = []
    trunc = False
    while not trunc:
        _, _, _, trunc, info = env.step(np.zeros(1))
        ns.append(info["n_steps"])
    assert ns == [5, 5, 2]


def test_gym_make():
    env = gym.make("Furuta-v0")
    assert env.spec.max_episode_steps is None  # env truncates itself
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    env.step(env.action_space.sample())
    assert isinstance(env.unwrapped, FurutaEnv)

    env = gym.make("Furuta-v0", max_episode_steps=3, init_noise=0.0)
    _, info = env.reset()
    np.testing.assert_allclose(info["state"], [0.0, -math.pi, 0.0, 0.0])
    truncs = [env.step(np.zeros(1, dtype=np.float32))[3] for _ in range(3)]
    assert truncs == [False, False, True]


def test_render_rgb_array():
    pytest.importorskip("matplotlib")
    env = FurutaEnv(render_mode="rgb_array")
    env.reset(seed=0)
    img = env.render()
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
    env.close()


def test_upright_velocity_penalty_optional():
    """Penalty is off by default and only acts in the upper half (cos alpha > 0)."""
    from furuta.envs.furuta_env import compute_reward

    assert compute_reward(0.0, 0.0, 0.0, alpha_dot=5.0) == pytest.approx(1.0)
    assert compute_reward(0.0, 0.0, 0.0, 5.0, upright_vel_penalty=0.01) == pytest.approx(1.0 - 0.25)
    # lower half (hanging, swinging fast): unaffected
    assert compute_reward(0.0, math.pi, 0.0, 10.0, 0.01) == pytest.approx(0.0)
    env = FurutaEnv(upright_vel_penalty=0.01)
    env.reset(seed=0, options={"state": [0.0, 0.0, 0.0, 3.0]})
    _, r, *_ = env.step(np.zeros(1, np.float32))
    assert r < 0.95
