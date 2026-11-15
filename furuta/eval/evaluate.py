"""Roll out any policy in a FurutaEnv-like environment and compute metrics.

A *policy* is either
  * a callable ``obs -> action``, or
  * an object with ``.act(obs)`` (optionally ``.act(obs, deterministic=...)``)
    and an optional ``.reset()`` called at the start of every episode.

Episode ``i`` is reset with ``seed + i`` so results are reproducible and
different methods see identical initial states.

The environment must follow the FurutaEnv contract: ``info`` returned by
``reset`` and ``step`` contains ``"alpha"`` (wrapped, 0 = upright),
``"theta"`` and ``"params"`` (with ``.dt``). ``terminated`` means the arm
travel limit was exceeded.

Note: an episode that hits the arm travel limit is never a success, even if
it balanced for >= 3 s first (the proposal requires the arm to stay within
+/-180 deg the whole time). Violations are also reported via ``violation_rate``.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .metrics import balance_metrics, mean_std


class _PolicyAdapter:
    """Uniform ``reset()`` / ``__call__(obs)`` interface over policy styles."""

    def __init__(self, policy: Any, deterministic: bool = True):
        if hasattr(policy, "act"):
            self._act = policy.act
        elif callable(policy):
            self._act = policy
        else:
            raise TypeError("policy must be callable or have an .act(obs) method")
        self._reset = getattr(policy, "reset", None) if hasattr(policy, "act") else None
        if self._reset is not None and not callable(self._reset):
            self._reset = None
        self._kwargs = {}
        if hasattr(policy, "act") and _accepts_kwarg(self._act, "deterministic"):
            self._kwargs = {"deterministic": deterministic}

    def reset(self) -> None:
        if self._reset is not None:
            self._reset()

    def __call__(self, obs):
        return self._act(obs, **self._kwargs)


def _accepts_kwarg(fn: Callable, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _nan_mean(x) -> float:
    return mean_std(x)[0]


@dataclass
class EvalResult:
    """Per-episode outcomes of :func:`evaluate` plus summary statistics."""

    dt: float
    threshold_deg: float
    hold_s: float
    seeds: list[int] = field(default_factory=list)
    success: list[bool] = field(default_factory=list)
    time_to_balance: list[float] = field(default_factory=list)  # NaN if not successful
    returns: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)  # number of env steps
    terminated: list[bool] = field(default_factory=list)  # arm-limit violation
    max_abs_theta: list[float] = field(default_factory=list)  # incl. reset sample [rad]
    trajectories: list[dict[str, np.ndarray]] | None = None  # only if record=True

    @property
    def n_episodes(self) -> int:
        return len(self.success)

    @property
    def success_rate(self) -> float:
        return float(np.mean(self.success)) if self.success else float("nan")

    @property
    def ttb_mean(self) -> float:
        """Mean time to balance over successful episodes (NaN if none)."""
        return mean_std(self.time_to_balance)[0]

    @property
    def ttb_std(self) -> float:
        return mean_std(self.time_to_balance)[1]

    @property
    def mean_return(self) -> float:
        return _nan_mean(self.returns)

    @property
    def std_return(self) -> float:
        return mean_std(self.returns)[1]

    @property
    def violation_rate(self) -> float:
        return float(np.mean(self.terminated)) if self.terminated else float("nan")

    @property
    def mean_length(self) -> float:
        return _nan_mean(self.lengths)

    @property
    def interaction_steps(self) -> int:
        """Total env steps used by this evaluation."""
        return int(sum(self.lengths))

    @property
    def interaction_seconds(self) -> float:
        """Total simulated time used by this evaluation [s]."""
        return float(sum(self.lengths) * self.dt)

    def summary(self) -> dict[str, float]:
        return {
            "n_episodes": self.n_episodes,
            "success_rate": self.success_rate,
            "n_success": int(sum(self.success)),
            "ttb_mean": self.ttb_mean,
            "ttb_std": self.ttb_std,
            "mean_return": self.mean_return,
            "std_return": self.std_return,
            "violation_rate": self.violation_rate,
            "mean_length": self.mean_length,
            "max_abs_theta": float(np.max(self.max_abs_theta)) if self.max_abs_theta else float("nan"),
        }


def _get_dt(info: dict, env: Any) -> float:
    params = info.get("params") if isinstance(info, dict) else None
    if params is not None and hasattr(params, "dt"):
        return float(params.dt)
    for obj in (env, getattr(env, "unwrapped", None)):
        if obj is None:
            continue
        if hasattr(obj, "params") and hasattr(obj.params, "dt"):
            return float(obj.params.dt)
        if isinstance(getattr(obj, "dt", None), (int, float)):
            return float(obj.dt)
    raise ValueError("cannot determine dt: pass dt= or provide info['params'].dt")


def evaluate(
    policy: Any,
    env: Any,
    n_episodes: int = 20,
    seed: int = 0,
    deterministic: bool = True,
    record: bool = False,
    threshold_deg: float = 10.0,
    hold_s: float = 3.0,
    dt: float | None = None,
    reset_options: dict | None = None,
    max_steps: int | None = None,
) -> EvalResult:
    """Run ``n_episodes`` episodes and collect balance metrics.

    Args:
        policy: callable ``obs -> action`` or object with ``.act`` / ``.reset``.
        env: Gymnasium env following the FurutaEnv info contract.
        n_episodes: number of evaluation episodes (proposal: 20).
        seed: episode ``i`` is reset with ``seed + i``.
        deterministic: forwarded as ``act(obs, deterministic=...)`` when the
            policy's ``act`` accepts it (e.g. SAC mean action).
        record: store per-episode ``obs``, ``actions``, ``rewards``,
            ``alphas``, ``thetas`` and ``t`` arrays in ``result.trajectories``.
        threshold_deg, hold_s: success definition (see ``metrics``).
        dt: override control period; default ``info['params'].dt``.
        reset_options: passed to ``env.reset(options=...)``.
        max_steps: optional safety cap on steps per episode.
    """
    if n_episodes < 1:
        raise ValueError("n_episodes must be >= 1")
    pol = _PolicyAdapter(policy, deterministic=deterministic)
    act_shape = getattr(getattr(env, "action_space", None), "shape", None)
    res = EvalResult(dt=float("nan"), threshold_deg=threshold_deg, hold_s=hold_s)
    if record:
        res.trajectories = []

    for ep in range(n_episodes):
        ep_seed = int(seed) + ep
        obs, info = env.reset(seed=ep_seed, options=reset_options)
        ep_dt = float(dt) if dt is not None else _get_dt(info, env)
        if math.isnan(res.dt):
            res.dt = ep_dt
        pol.reset()

        alphas = [float(info["alpha"])]
        thetas = [float(info["theta"])]
        obs_list = [np.asarray(obs, dtype=float)] if record else None
        act_list, rew_list = ([], []) if record else (None, None)
        ret, steps, term = 0.0, 0, False
        while True:
            action = np.asarray(pol(obs), dtype=np.float32)
            if act_shape is not None:
                action = action.reshape(act_shape)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            ret += float(reward)
            alphas.append(float(info["alpha"]))
            thetas.append(float(info["theta"]))
            if record:
                obs_list.append(np.asarray(obs, dtype=float))
                act_list.append(np.array(action, dtype=float))
                rew_list.append(float(reward))
            if terminated:
                term = True
            if terminated or truncated or (max_steps is not None and steps >= max_steps):
                break

        success, ttb = balance_metrics(alphas, ep_dt, threshold_deg, hold_s)
        if term:  # arm-limit violation voids success
            success, ttb = False, float("nan")
        res.seeds.append(ep_seed)
        res.success.append(bool(success))
        res.time_to_balance.append(ttb)
        res.returns.append(ret)
        res.lengths.append(steps)
        res.terminated.append(term)
        res.max_abs_theta.append(float(np.max(np.abs(thetas))))
        if record:
            res.trajectories.append(
                {
                    "obs": np.stack(obs_list),
                    "actions": np.stack(act_list) if act_list else np.zeros((0,) + (act_shape or (1,))),
                    "rewards": np.asarray(rew_list),
                    "alphas": np.asarray(alphas),
                    "thetas": np.asarray(thetas),
                    "t": np.arange(len(alphas)) * ep_dt,
                    "seed": ep_seed,
                }
            )
    return res
