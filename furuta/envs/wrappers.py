"""Wrappers for the Furuta environments: domain randomization and action repeat."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.utils import seeding

from furuta.sim.params import FurutaParams


class DomainRandomization(gym.Wrapper):
    """Resample pendulum mass/length/friction scales and actuation delay each reset.

    Scales are drawn uniformly from [1 - x, 1 + x]; delay uniformly from
    the multiples of ``params.dt_sim`` within ``delay=(lo, hi)`` seconds.
    The resulting ``base_params.perturbed(...)`` is installed with
    ``env.unwrapped.set_params`` before the inner reset. Sampled values are
    reported in ``info["dr"]`` on reset.

    The wrapper keeps its own RNG, seeded from ``reset(seed=...)`` (same seed
    as the inner env), so episodes are reproducible. Passing
    ``options={"params": p}`` bypasses randomization for that reset
    (``info["dr"] = None``).
    """

    def __init__(
        self,
        env: gym.Env,
        mass: float = 0.3,
        length: float = 0.3,
        friction: float = 0.3,
        delay: tuple[float, float] = (0.0, 0.02),
        base_params: FurutaParams | None = None,
    ):
        super().__init__(env)
        for name, v in (("mass", mass), ("length", length), ("friction", friction)):
            if not 0.0 <= v < 1.0:
                raise ValueError(f"{name} range must be in [0, 1), got {v}")
        if len(delay) != 2 or delay[0] < 0 or delay[1] < delay[0]:
            raise ValueError(f"delay must be (lo, hi) with 0 <= lo <= hi, got {delay}")
        self.mass, self.length, self.friction = float(mass), float(length), float(friction)
        self.delay = (float(delay[0]), float(delay[1]))
        self.base_params = base_params or env.unwrapped.params
        self._dr_rng: np.random.Generator | None = None
        self.last_dr: dict[str, float] | None = None

    def sample(self) -> dict[str, float]:
        """Draw one set of randomization values (advances the wrapper RNG)."""
        if self._dr_rng is None:
            self._dr_rng, _ = seeding.np_random()
        rng = self._dr_rng
        dt_sim = self.base_params.dt_sim
        # Uniform over the multiples of dt_sim inside [lo, hi] (the simulator
        # resolves delay at dt_sim granularity anyway).
        kmin = math.ceil(self.delay[0] / dt_sim - 1e-9)
        kmax = math.floor(self.delay[1] / dt_sim + 1e-9)
        if kmin > kmax:  # range narrower than dt_sim
            kmin = kmax = round(self.delay[0] / dt_sim)
        d = round(int(rng.integers(kmin, kmax + 1)) * dt_sim, 12)
        return {
            "mass_scale": float(rng.uniform(1.0 - self.mass, 1.0 + self.mass)),
            "length_scale": float(rng.uniform(1.0 - self.length, 1.0 + self.length)),
            "friction_scale": float(rng.uniform(1.0 - self.friction, 1.0 + self.friction)),
            "delay": float(d),
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._dr_rng, _ = seeding.np_random(seed)
        if options is not None and options.get("params") is not None:
            self.last_dr = None
        else:
            self.last_dr = self.sample()
            self.env.unwrapped.set_params(self.base_params.perturbed(**self.last_dr))
        obs, info = self.env.reset(seed=seed, options=options)
        info["dr"] = None if self.last_dr is None else dict(self.last_dr)
        return obs, info


class ActionRepeat(gym.Wrapper):
    """Repeat each action k times, summing rewards (e.g. k=5 -> 0.1 s for PILCO).

    Stops early on terminated/truncated. Returns the last obs/info, with
    ``info["n_steps"]`` = number of inner steps actually taken.
    """

    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = int(k)

    def step(self, action):
        total = 0.0
        terminated = truncated = False
        obs, info = None, {}
        n = 0
        for _ in range(self.k):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            n += 1
            if terminated or truncated:
                break
        info = dict(info)
        info["n_steps"] = n
        return obs, total, terminated, truncated, info
