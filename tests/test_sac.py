"""Unit tests for the from-scratch Soft Actor-Critic (furuta.agents.sac)."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Normal, TanhTransform, TransformedDistribution

import furuta.agents.sac.agent as agent_mod
from furuta.agents.sac import Actor, ReplayBuffer, SACAgent, SACConfig, TwinQ
from furuta.envs import FurutaEnv
from furuta.eval import evaluate

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
OBS_DIM, ACT_DIM = 5, 1
SMALL = (32, 32)


def make_agent(obs_dim=OBS_DIM, act_dim=ACT_DIM, seed=0, **kw):
    torch.manual_seed(seed)
    kw.setdefault("hidden", SMALL)
    kw.setdefault("batch_size", 64)
    return SACAgent(obs_dim, act_dim, SACConfig(**kw))


def random_batch(n=32, obs_dim=OBS_DIM, act_dim=ACT_DIM, seed=0, done=0.0):
    g = torch.Generator().manual_seed(seed)
    return {
        "obs": torch.randn(n, obs_dim, generator=g),
        "act": torch.rand(n, act_dim, generator=g) * 2 - 1,
        "rew": torch.randn(n, generator=g),
        "next_obs": torch.randn(n, obs_dim, generator=g),
        "done": torch.full((n,), float(done)),
    }


# --------------------------------------------------------------------------
# Actor
# --------------------------------------------------------------------------
class TestActor:
    def test_shapes_and_range(self):
        torch.manual_seed(0)
        actor = Actor(OBS_DIM, 3, SMALL)
        obs = torch.randn(17, OBS_DIM)
        a, logp = actor(obs)
        assert a.shape == (17, 3) and logp.shape == (17,)
        assert torch.all(a.abs() < 1) and torch.isfinite(logp).all()
        # Extreme inputs: float32 tanh may round to exactly +-1, but never beyond,
        # and logp (computed from u, not atanh(a)) stays finite.
        a_big, logp_big = actor(obs * 1e3)
        assert torch.all(a_big.abs() <= 1) and torch.isfinite(logp_big).all()
        a1, lp1 = actor(obs[0])  # unbatched
        assert a1.shape == (3,) and lp1.shape == ()
        a2, lp2 = actor(obs, with_logprob=False)
        assert a2.shape == (17, 3) and lp2 is None

    def test_deterministic_is_tanh_mu_and_repeatable(self):
        torch.manual_seed(0)
        actor = Actor(OBS_DIM, 2, SMALL)
        obs = torch.randn(8, OBS_DIM)
        a1, _ = actor(obs, deterministic=True)
        a2, _ = actor(obs, deterministic=True)
        mu, _ = actor.net(obs).chunk(2, dim=-1)
        assert torch.equal(a1, a2)
        torch.testing.assert_close(a1, torch.tanh(mu))
        # stochastic samples differ
        s1, _ = actor(obs)
        s2, _ = actor(obs)
        assert not torch.equal(s1, s2)

    @pytest.mark.parametrize("act_dim", [1, 3])
    def test_logprob_matches_torch_distributions(self, monkeypatch, act_dim):
        torch.manual_seed(1)
        actor = Actor(OBS_DIM, act_dim, SMALL)
        obs = torch.randn(64, OBS_DIM)
        # Moderate noise so |u| stays well away from where tanh saturates.
        eps = torch.randn(64, act_dim).clamp(-2.5, 2.5)
        monkeypatch.setattr(torch, "randn_like", lambda x: eps.clone())
        a, logp = actor(obs)

        mu, log_std = actor.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(agent_mod.LOG_STD_MIN, agent_mod.LOG_STD_MAX)
        std = log_std.exp()
        u = mu + std * eps
        torch.testing.assert_close(a, torch.tanh(u))

        base = Normal(mu, std)
        tanh_t = TanhTransform()
        dist = TransformedDistribution(base, [tanh_t])
        ref_exact = (base.log_prob(u) - tanh_t.log_abs_det_jacobian(u, torch.tanh(u))).sum(-1)
        torch.testing.assert_close(logp, ref_exact, atol=1e-4, rtol=1e-4)
        # Same via log_prob(a) (internally atanh(a); fine away from +-1).
        assert torch.all(a.abs() < 0.999)
        ref_dist = dist.log_prob(a).sum(-1)
        torch.testing.assert_close(logp, ref_dist, atol=2e-3, rtol=1e-3)

    def test_logprob_stable_when_saturated(self):
        """Huge pre-tanh means: logp must stay finite (stable softplus form)."""
        actor = Actor(2, 1, (8,))
        with torch.no_grad():
            for p in actor.parameters():
                p.zero_()
            actor.net[-1].bias.copy_(torch.tensor([30.0, -5.0]))  # mu=30, log_std=-5
        a, logp = actor(torch.zeros(4, 2))
        assert torch.isfinite(logp).all()
        assert torch.all(a <= 1.0) and torch.all(a >= -1.0)


def test_twinq_shapes():
    torch.manual_seed(0)
    q = TwinQ(OBS_DIM, 2, SMALL)
    q1, q2 = q(torch.randn(9, OBS_DIM), torch.rand(9, 2))
    assert q1.shape == (9,) and q2.shape == (9,)
    assert not torch.equal(q1, q2)  # independent heads


# --------------------------------------------------------------------------
# ReplayBuffer
# --------------------------------------------------------------------------
class TestReplayBuffer:
    def test_add_sample_shapes_dtypes(self):
        buf = ReplayBuffer(OBS_DIM, 2, capacity=100)
        for i in range(10):
            buf.add(np.full(OBS_DIM, i), np.full(2, i / 10), float(i), np.full(OBS_DIM, i + 1), False)
        assert len(buf) == 10
        b = buf.sample(32, np.random.default_rng(0), "cpu")
        assert set(b) == {"obs", "act", "rew", "next_obs", "done"}
        assert b["obs"].shape == (32, OBS_DIM) and b["next_obs"].shape == (32, OBS_DIM)
        assert b["act"].shape == (32, 2) and b["rew"].shape == (32,) and b["done"].shape == (32,)
        for v in b.values():
            assert v.dtype == torch.float32
        # transitions stay aligned across fields
        torch.testing.assert_close(b["obs"][:, 0], b["rew"])
        torch.testing.assert_close(b["next_obs"][:, 0], b["rew"] + 1)
        torch.testing.assert_close(b["act"][:, 0], b["rew"] / 10)
        # never samples unfilled slots
        assert b["rew"].max() <= 9

    def test_fifo_wraparound_and_size_cap(self):
        buf = ReplayBuffer(1, 1, capacity=5)
        for i in range(12):
            buf.add([i], [0.0], float(i), [i], False)
        assert len(buf) == 5 and buf.size == 5
        assert buf.ptr == 12 % 5
        # Oldest overwritten: holds exactly the last 5 rewards 7..11.
        assert sorted(buf.rew.tolist()) == [7, 8, 9, 10, 11]
        assert buf.rew[0] == 10 and buf.rew[1] == 11 and buf.rew[2] == 7
        b = buf.sample(200, np.random.default_rng(0), "cpu")
        assert set(b["rew"].tolist()) <= {7.0, 8.0, 9.0, 10.0, 11.0}

    def test_done_is_termination_flag(self):
        buf = ReplayBuffer(1, 1, capacity=10)
        buf.add([0], [0], 0.0, [1], False)
        buf.add([0], [0], 0.0, [1], True)
        buf.add([0], [0], 0.0, [1], np.bool_(True))
        buf.add([0], [0], 0.0, [1], 0)
        assert buf.done.dtype == np.float32
        assert buf.done[:4].tolist() == [0.0, 1.0, 1.0, 0.0]


# --------------------------------------------------------------------------
# SACAgent.update
# --------------------------------------------------------------------------
class TestUpdate:
    def test_stats_finite_and_counter(self):
        agent = make_agent()
        stats = agent.update(random_batch())
        assert set(stats) == {"critic_loss", "actor_loss", "alpha_loss", "alpha", "q_mean", "entropy"}
        assert all(isinstance(v, float) and math.isfinite(v) for v in stats.values())
        assert agent.n_updates == 1
        agent.update(random_batch(seed=1))
        assert agent.n_updates == 2
        # critic grads re-enabled after the actor step; target never trainable
        assert all(p.requires_grad for p in agent.critic.parameters())
        assert not any(p.requires_grad for p in agent.critic_targ.parameters())

    def test_polyak_target_update(self):
        tau = 0.1
        agent = make_agent(tau=tau)
        # Make target != online so the check is non-trivial.
        with torch.no_grad():
            for p in agent.critic_targ.parameters():
                p.add_(0.5)
        old_targ = [p.detach().clone() for p in agent.critic_targ.parameters()]
        agent.update(random_batch())
        for p, pt, old in zip(agent.critic.parameters(), agent.critic_targ.parameters(), old_targ):
            torch.testing.assert_close(pt, (1 - tau) * old + tau * p.detach())

    def test_initial_target_equals_online(self):
        agent = make_agent()
        for p, pt in zip(agent.critic.parameters(), agent.critic_targ.parameters()):
            assert torch.equal(p, pt) and p.data_ptr() != pt.data_ptr()

    def test_alpha_decreases_when_entropy_above_target(self):
        agent = make_agent(target_entropy=-20.0, lr_alpha=1e-2)
        a0 = agent.alpha.item()
        for i in range(5):
            stats = agent.update(random_batch(seed=i))
        assert stats["entropy"] > -20.0
        assert agent.alpha.item() < a0

    def test_alpha_increases_when_entropy_below_target(self):
        agent = make_agent(target_entropy=20.0, lr_alpha=1e-2)
        a0 = agent.alpha.item()
        for i in range(5):
            stats = agent.update(random_batch(seed=i))
        assert stats["entropy"] < 20.0
        assert agent.alpha.item() > a0

    def test_alpha_fixed_without_auto(self):
        agent = make_agent(auto_alpha=False, init_alpha=0.3)
        for i in range(3):
            stats = agent.update(random_batch(seed=i))
        assert agent.alpha.item() == pytest.approx(0.3)
        assert stats["alpha_loss"] == 0.0

    def test_critic_loss_decreases_on_fixed_batch(self):
        agent = make_agent(lr_critic=1e-3, gamma=0.5)
        batch = random_batch(n=32)
        losses = [agent.update(batch)["critic_loss"] for _ in range(200)]
        assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:10])

    def test_target_drops_bootstrap_on_done(self, monkeypatch):
        """With a target critic that outputs 100, done=1 rows must have target == r."""
        gamma = 0.9
        agent = make_agent(gamma=gamma)

        class ConstQ(torch.nn.Module):
            def forward(self, o, a):
                v = torch.full(o.shape[:1], 100.0)
                return v, v + 1.0

        agent.critic_targ = ConstQ()
        batch = random_batch(n=16)
        batch["done"] = torch.tensor([1.0, 0.0] * 8)

        captured = []
        real_mse = F.mse_loss

        def spy(inp, target, *a, **k):
            captured.append(target.detach().clone())
            return real_mse(inp, target, *a, **k)

        monkeypatch.setattr(agent_mod.F, "mse_loss", spy)
        # Reproduce the next-action sample: the first randn_like in update() is actor(o2).
        torch.manual_seed(123)
        with torch.no_grad():
            _, logp2 = agent.actor(batch["next_obs"])
        alpha = agent.alpha.item()
        torch.manual_seed(123)
        agent.update(batch)

        target = captured[0]
        term = batch["done"] == 1
        torch.testing.assert_close(target[term], batch["rew"][term])
        expected = batch["rew"] + gamma * (100.0 - alpha * logp2)  # min(100, 101) = 100
        torch.testing.assert_close(target[~term], expected[~term])

    def test_q_regresses_to_reward_on_terminal(self):
        agent = make_agent(gamma=0.99, lr_critic=3e-3)
        batch = random_batch(n=16, done=1.0)
        for _ in range(400):
            agent.update(batch)
        with torch.no_grad():
            q1, q2 = agent.critic(batch["obs"], batch["act"])
        assert (q1 - batch["rew"]).abs().max() < 0.15
        assert (q2 - batch["rew"]).abs().max() < 0.15


# --------------------------------------------------------------------------
# act / evaluate integration
# --------------------------------------------------------------------------
class TestAct:
    def test_act_shape_and_range(self):
        agent = make_agent(act_dim=2)
        obs = np.random.default_rng(0).normal(size=OBS_DIM) * 100
        for det in (True, False):
            a = agent.act(obs, deterministic=det)
            assert isinstance(a, np.ndarray) and a.shape == (2,)
            assert np.all(np.abs(a) <= 1.0)
        np.testing.assert_array_equal(agent.act(obs), agent.act(obs))
        # list/float64 input is accepted
        assert agent.act(list(obs)).dtype == np.float32

    def test_evaluate_on_furuta_env(self):
        env = FurutaEnv(max_episode_steps=50)
        agent = make_agent(obs_dim=env.observation_space.shape[0], act_dim=env.action_space.shape[0])
        res = evaluate(agent, env, n_episodes=1, seed=0)
        s = res.summary()
        assert s["n_episodes"] == 1
        assert math.isfinite(s["mean_return"])
        assert 1 <= s["mean_length"] <= 50


# --------------------------------------------------------------------------
# save / load
# --------------------------------------------------------------------------
def test_save_load_roundtrip(tmp_path):
    agent = make_agent(hidden=(16, 24), tau=0.05, gamma=0.95)
    for i in range(3):
        agent.update(random_batch(seed=i))
    path = tmp_path / "sub" / "ckpt.pt"
    agent.save(path)
    assert path.exists()

    loaded = SACAgent.load(path)
    assert loaded.cfg == agent.cfg and isinstance(loaded.cfg.hidden, tuple)
    assert loaded.n_updates == agent.n_updates == 3
    assert loaded.alpha.item() == agent.alpha.item()
    assert loaded.log_alpha.requires_grad

    obs = np.random.default_rng(0).normal(size=(10, OBS_DIM)).astype(np.float32)
    for o in obs:
        np.testing.assert_array_equal(loaded.act(o), agent.act(o))
    b = random_batch()
    with torch.no_grad():
        for net in ("critic", "critic_targ"):
            q_a = getattr(agent, net)(b["obs"], b["act"])
            q_b = getattr(loaded, net)(b["obs"], b["act"])
            for x, y in zip(q_a, q_b):
                assert torch.equal(x, y)
    # loaded agent can keep training
    assert math.isfinite(loaded.update(b)["critic_loss"])


# --------------------------------------------------------------------------
# End-to-end learning sanity: 1-step bandit, r = -(a - 0.5)^2, always terminal
# --------------------------------------------------------------------------
def test_bandit_learns_target_action():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    agent = SACAgent(1, 1, SACConfig(hidden=(32, 32), batch_size=64, lr_actor=1e-3,
                                     lr_critic=1e-3, lr_alpha=1e-3))
    buf = ReplayBuffer(1, 1, capacity=5000)
    obs = np.zeros(1, np.float32)

    def step(a):
        buf.add(obs, a, -float((a[0] - 0.5) ** 2), obs, True)

    for _ in range(256):
        step(rng.uniform(-1, 1, size=1).astype(np.float32))
    for _ in range(1500):
        step(agent.act(obs, deterministic=False))
        agent.update(buf.sample(64, rng, "cpu"))

    a_det = float(agent.act(obs)[0])
    assert abs(a_det - 0.5) < 0.15, a_det


# --------------------------------------------------------------------------
# scripts/train_sac.py end-to-end
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def train_sac():
    spec = importlib.util.spec_from_file_location("train_sac", ROOT / "scripts" / "train_sac.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    torch.set_num_threads(1)


@pytest.mark.parametrize("extra", [[], ["--dr"]], ids=["nominal", "dr"])
def test_train_sac_main_tiny(train_sac, tmp_path, extra):
    out = tmp_path / "run"
    train_sac.main([
        "--total-steps", "300", "--start-steps", "100", "--update-after", "100",
        "--eval-every", "300", "--eval-episodes", "1", "--hidden", "16", "16",
        "--batch-size", "32", "--out", str(out), *extra,
    ])
    for f in ("config.json", "progress.csv", "train_episodes.csv", "best.pt", "final.pt"):
        assert (out / f).exists(), f
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["tag"] == ("furuta_dr" if extra else "furuta")
    assert cfg["sac"]["hidden"] == [16, 16]
    with open(out / "progress.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and int(rows[0]["step"]) == 300
    assert math.isfinite(float(rows[0]["critic_loss"]))
    final = SACAgent.load(out / "final.pt")
    assert final.n_updates == 300 - 100 + 1  # updates from step 100 through 300 inclusive
    assert final.cfg.hidden == (16, 16)


def test_train_sac_resume_extends_run(tmp_path):
    """--resume continues from resume.pt (optimizers, buffer, counters) and can extend total steps."""
    from scripts.train_sac import main as train_main

    common = ["--start-steps", "100", "--update-after", "100", "--eval-every", "200",
              "--eval-episodes", "1", "--hidden", "16", "16", "--checkpoint-every", "200",
              "--out", str(tmp_path)]
    train_main(["--total-steps", "400", *common])
    ck1 = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert ck1["step"] == 400 and len(ck1["buffer"]["rew"]) == 400
    assert ck1["agent"]["n_updates"] == 301

    train_main(["--total-steps", "800", "--resume", *common])
    ck2 = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert ck2["step"] == 800 and len(ck2["buffer"]["rew"]) == 800
    assert ck2["agent"]["n_updates"] == 701  # continued, not restarted
    assert len(ck2["agent"]["critic_opt"]["state"]) > 0
    steps = [int(r.split(",")[0]) for r in (tmp_path / "progress.csv").read_text().splitlines()[1:]]
    assert steps == [200, 400, 600, 800]
    assert (tmp_path / "config_resume.json").exists()


def test_replay_buffer_state_roundtrip_with_wraparound():
    buf = ReplayBuffer(2, 1, capacity=5)
    for i in range(7):
        buf.add(np.full(2, i), np.full(1, i), float(i), np.full(2, i), False)
    state = buf.state_dict()
    assert list(state["rew"]) == [2, 3, 4, 5, 6]  # chronological
    small = ReplayBuffer(2, 1, capacity=3)
    small.load_state_dict(state)
    assert len(small) == 3 and sorted(small.rew.tolist()) == [4, 5, 6]
