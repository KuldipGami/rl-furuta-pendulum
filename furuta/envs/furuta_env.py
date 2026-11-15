"""Gymnasium environment for the simulated Furuta pendulum (proposal section 1).

Observation (float32, shape (5,)):
    [theta, sin(alpha), cos(alpha), theta_dot, alpha_dot]
Action (float32, shape (1,)), normalized to [-1, 1]:
    physical arm acceleration a = clip(action, -1, 1) * params.a_max  [rad/s^2]
Reward:
    r = (1 + cos alpha)/2 - 0.1 (theta/pi)^2 - 0.01 (a/a_max)^2
    and an extra -100 on the step where |theta| > params.theta_limit (terminated).
    Optional (off by default, NOT in the proposal): upright velocity penalty
        - upright_vel_penalty * max(cos alpha, 0) * alpha_dot^2
    which removes the "spin through the top" local optimum SAC falls into
    with the proposal reward, without penalizing swing-up in the lower half.
Episode:
    starts hanging (alpha = pi) with uniform noise; truncated after
    max_episode_steps control steps (500 = 10 s at 50 Hz). The time limit is
    handled here, so no TimeLimit wrapper is needed (or registered).
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from furuta.sim.dynamics import FurutaSim, wrap_angle
from furuta.sim.params import FurutaParams

TERMINATION_PENALTY = -100.0

# Observation bounds. The arm can overshoot theta_limit by at most
# omega_max * dt before termination; velocities are generous margins. The
# observation is clipped to these bounds as a last-resort guard (info["state"]
# always carries the raw, unclipped state).
_THETA_BOUND = 2.0 * math.pi
_ALPHA_DOT_BOUND = 100.0


def compute_reward(
    theta: float,
    alpha: float,
    action_norm: float,
    alpha_dot: float = 0.0,
    upright_vel_penalty: float = 0.0,
) -> float:
    """Shaped reward of the proposal; action_norm = a / a_max in [-1, 1].

    With upright_vel_penalty > 0, also subtracts
    upright_vel_penalty * max(cos alpha, 0) * alpha_dot^2 (see module docstring).
    """
    r = (
        0.5 * (1.0 + math.cos(alpha))
        - 0.1 * (theta / math.pi) ** 2
        - 0.01 * action_norm**2
    )
    if upright_vel_penalty:
        r -= upright_vel_penalty * max(math.cos(alpha), 0.0) * alpha_dot**2
    return r


class FurutaEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        params: FurutaParams | None = None,
        init_noise: float = 0.05,
        max_episode_steps: int | None = 500,
        render_mode: str | None = None,
        upright_vel_penalty: float = 0.0,
        init_state=(0.0, math.pi, 0.0, 0.0),
    ):
        super().__init__()
        self._params = params or FurutaParams()
        self.sim = FurutaSim(self._params)
        self.init_noise = float(init_noise)
        self.init_state = np.asarray(init_state, dtype=float).reshape(4)
        self.max_episode_steps = max_episode_steps
        self.upright_vel_penalty = float(upright_vel_penalty)
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / self._params.dt))}

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        thd_bound = max(50.0, 2.0 * self._params.omega_max)
        high = np.array(
            [_THETA_BOUND, 1.0, 1.0, thd_bound, _ALPHA_DOT_BOUND], dtype=np.float32
        )
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self._steps = 0
        self._last_action = 0.0
        self._fig = None

    # -- parameters -------------------------------------------------------
    @property
    def params(self) -> FurutaParams:
        """Parameters most recently set (active from the next reset on)."""
        return self._params

    def set_params(self, params: FurutaParams) -> None:
        """Set simulator parameters; takes effect at the next reset()."""
        if not isinstance(params, FurutaParams):
            raise TypeError(f"expected FurutaParams, got {type(params).__name__}")
        self._params = params

    # -- gym API ------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        if options.get("params") is not None:
            self.set_params(options["params"])
        self.sim.set_params(self._params)

        if options.get("state") is not None:
            x0 = np.asarray(options["state"], dtype=float).reshape(4)
        else:
            x0 = self.init_state.copy()  # default: hanging at rest
            x0 += self.np_random.uniform(-self.init_noise, self.init_noise, size=4)
        self.sim.reset(x0)
        self._steps = 0
        self._last_action = 0.0
        return self._obs(), self._info()

    def step(self, action):
        p = self.sim.params
        a_norm = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        self._last_action = a_norm
        x = self.sim.step(a_norm * p.a_max)
        self._steps += 1

        theta, alpha = float(x[0]), float(x[1])
        reward = compute_reward(theta, alpha, a_norm, float(x[3]), self.upright_vel_penalty)
        terminated = bool(abs(theta) > p.theta_limit)
        if terminated:
            reward += TERMINATION_PENALTY
        truncated = bool(
            self.max_episode_steps is not None and self._steps >= self.max_episode_steps
        )
        return self._obs(), float(reward), terminated, truncated, self._info()

    # -- helpers ------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        th, al, thd, ald = self.sim.state
        obs = np.array(
            [th, math.sin(al), math.cos(al), thd, ald], dtype=np.float32
        )
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _info(self) -> dict[str, Any]:
        x = self.sim.state
        x[1] = float(wrap_angle(x[1]))
        return {
            "state": x,
            "theta": float(x[0]),
            "alpha": float(x[1]),
            "time": float(self.sim.time),
            "applied_action": float(self.sim.applied_action),
            "params": self.sim.params,
        }

    # -- rendering ------------------------------------------------------------
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        import matplotlib

        matplotlib.use("Agg", force=False)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        p = self.sim.params
        th, al = float(self.sim.state[0]), float(self.sim.state[1])
        if self._fig is None:
            self._fig = Figure(figsize=(6, 3), dpi=80)
            FigureCanvasAgg(self._fig)
        fig = self._fig
        fig.clear()
        ax_top, ax_side = fig.subplots(1, 2)
        r, L = p.r_arm, p.L_p
        lim = 1.2 * (r + L)

        # Top view: arm rotating about the motor axis; pendulum's horizontal offset.
        ex, ey = r * math.cos(th), r * math.sin(th)
        tx, ty = -math.sin(th), math.cos(th)  # arm tangent
        off = L * math.sin(al)
        ax_top.plot([0, ex], [0, ey], "k-", lw=3)
        ax_top.plot([ex, ex - off * tx], [ey, ey - off * ty], "r-", lw=2)
        ax_top.plot(0, 0, "ko")
        for s in (1, -1):
            lt = s * p.theta_limit
            ax_top.plot([0, r * math.cos(lt)], [0, r * math.sin(lt)], ":", color="gray")
        ax_top.set_title("top")

        # Side view in the plane tangent to the arm tip.
        ax_side.axhline(0, color="gray", lw=0.5)
        ax_side.plot([0, -L * math.sin(al)], [0, L * math.cos(al)], "r-", lw=3)
        ax_side.plot(0, 0, "ko")
        ax_side.set_title(f"side  t={self.sim.time:.2f}s")
        for ax in (ax_top, ax_side):
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        return img

    def close(self):
        self._fig = None
