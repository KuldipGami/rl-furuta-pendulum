"""Soft Actor-Critic (Haarnoja et al. 2018, v2: twin Q, target nets, auto-entropy).

Plain PyTorch, single file. Actions live in [-1, 1] (tanh-squashed Gaussian),
matching FurutaEnv's normalized action space.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


@dataclass
class SACConfig:
    hidden: tuple[int, ...] = (256, 256)
    gamma: float = 0.99
    tau: float = 0.005  # Polyak averaging for target critics
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    batch_size: int = 256
    init_alpha: float = 0.2
    auto_alpha: bool = True
    target_entropy: float | None = None  # default: -act_dim
    grad_clip: float | None = None


def mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)

    def forward(self, obs: torch.Tensor, deterministic: bool = False, with_logprob: bool = True):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        if not with_logprob:
            return a, None
        # log N(u; mu, std) - sum log(1 - tanh(u)^2), numerically stable form
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    """Fixed-size FIFO buffer of (s, a, r, s', terminated) as float32 arrays."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 1_000_000):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros(capacity, np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.done = np.zeros(capacity, np.float32)  # 1 only on true termination, not truncation
        self.capacity, self.ptr, self.size = capacity, 0, 0

    def add(self, obs, act, rew, next_obs, terminated: bool) -> None:
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i] = next_obs, float(terminated)
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator, device) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        as_t = lambda x: torch.as_tensor(x[idx], device=device)  # noqa: E731
        return {
            "obs": as_t(self.obs),
            "act": as_t(self.act),
            "rew": as_t(self.rew),
            "next_obs": as_t(self.next_obs),
            "done": as_t(self.done),
        }

    def __len__(self) -> int:
        return self.size

    def state_dict(self) -> dict[str, np.ndarray]:
        """Stored transitions in chronological order (oldest first)."""
        if self.size < self.capacity:
            order = np.arange(self.size)
        else:
            order = (np.arange(self.capacity) + self.ptr) % self.capacity
        return {k: getattr(self, k)[order].copy() for k in ("obs", "act", "rew", "next_obs", "done")}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Refill from state_dict(); keeps the most recent `capacity` transitions."""
        n = len(state["rew"])
        keep = slice(max(0, n - self.capacity), n)
        m = keep.stop - keep.start
        for k in ("obs", "act", "rew", "next_obs", "done"):
            getattr(self, k)[:m] = state[k][keep]
        self.size, self.ptr = m, m % self.capacity


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, config: SACConfig | None = None, device: str = "cpu"):
        self.cfg = cfg = config or SACConfig()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.device = torch.device(device)
        self.actor = Actor(obs_dim, act_dim, cfg.hidden).to(self.device)
        self.critic = TwinQ(obs_dim, act_dim, cfg.hidden).to(self.device)
        self.critic_targ = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.log_alpha = torch.tensor(np.log(cfg.init_alpha), dtype=torch.float32,
                                      device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        self.target_entropy = cfg.target_entropy if cfg.target_entropy is not None else -float(act_dim)
        self.n_updates = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    # -- acting -----------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs, deterministic: bool = True) -> np.ndarray:
        """Policy action in [-1, 1]. Signature matches furuta.eval.evaluate()."""
        o = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        a, _ = self.actor(o, deterministic=deterministic, with_logprob=False)
        return a.squeeze(0).cpu().numpy()

    # -- learning ---------------------------------------------------------------
    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        cfg = self.cfg
        o, a, r, o2, d = batch["obs"], batch["act"], batch["rew"], batch["next_obs"], batch["done"]

        # Critic: soft Bellman target with clipped double-Q.
        with torch.no_grad():
            a2, logp2 = self.actor(o2)
            q1t, q2t = self.critic_targ(o2, a2)
            target = r + cfg.gamma * (1.0 - d) * (torch.min(q1t, q2t) - self.alpha * logp2)
        q1, q2 = self.critic(o, a)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if cfg.grad_clip:
            nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
        self.critic_opt.step()

        # Actor: maximize E[min Q - alpha log pi] (critic frozen for this step).
        self.critic.requires_grad_(False)
        a_pi, logp = self.actor(o)
        q_pi = torch.min(*self.critic(o, a_pi))
        actor_loss = (self.alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if cfg.grad_clip:
            nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip)
        self.actor_opt.step()
        self.critic.requires_grad_(True)

        # Temperature.
        alpha_loss = torch.tensor(0.0)
        if cfg.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

        # Target networks.
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.mul_(1.0 - cfg.tau).add_(p, alpha=cfg.tau)

        self.n_updates += 1
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "q_mean": q1.detach().mean().item(),
            "entropy": -logp.detach().mean().item(),
        }

    # -- persistence ------------------------------------------------------------
    def training_state(self) -> dict:
        """Everything needed to continue training exactly (incl. optimizer moments)."""
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_targ": self.critic_targ.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "n_updates": self.n_updates,
        }

    def load_training_state(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_targ.load_state_dict(state["critic_targ"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])
        self.n_updates = state["n_updates"]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.cfg),
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_targ": self.critic_targ.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "n_updates": self.n_updates,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "SACAgent":
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg_kwargs = {k: v for k, v in ck["config"].items()
                      if k in inspect.signature(SACConfig).parameters}
        cfg_kwargs["hidden"] = tuple(cfg_kwargs.get("hidden", (256, 256)))
        agent = cls(ck["obs_dim"], ck["act_dim"], SACConfig(**cfg_kwargs), device=device)
        agent.actor.load_state_dict(ck["actor"])
        agent.critic.load_state_dict(ck["critic"])
        agent.critic_targ.load_state_dict(ck["critic_targ"])
        with torch.no_grad():
            agent.log_alpha.copy_(ck["log_alpha"].to(device))
        agent.n_updates = ck["n_updates"]
        return agent
