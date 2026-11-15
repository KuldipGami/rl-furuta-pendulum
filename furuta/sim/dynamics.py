"""Furuta pendulum dynamics with arm angular acceleration as the control input.

State  x = [theta, alpha, theta_dot, alpha_dot]
    theta : arm angle [rad]            (0 = centre of travel, limit +/-pi)
    alpha : pendulum angle [rad]       (0 = upright, +/-pi = hanging down)
Input  u = commanded arm angular acceleration [rad/s^2]

Because the stepper motor is commanded in acceleration (it tracks a velocity
profile), the arm is a kinematic double integrator, theta_ddot = u, and only
the pendulum equation is nonlinear. Lagrangian derivation (slender pendulum,
inertia J_p about its pivot, COM at l_p, arm length r; cf. Cazzolato & Prime
2011 with the arm motion prescribed):

    J_p * alpha_ddot = - m l r cos(alpha) * u                 (arm coupling)
                       + J_p sin(alpha) cos(alpha) * theta_dot^2  (centrifugal)
                       + m g l sin(alpha)                        (gravity)
                       - b_p alpha_dot - c_p sign(alpha_dot)     (friction)

Sign convention: positive arm acceleration makes an upright pendulum fall
toward negative alpha (the bob lags behind the arm).

Actuator model: |u| <= a_max; the arm velocity saturates at +/-omega_max (the
motor cannot accelerate further in that direction); commands take effect after
`delay` seconds (resolved at dt_sim granularity). Integration is RK4 at dt_sim
with zero-order hold on the (delayed) command.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .params import FurutaParams

# Smoothing scale for Coulomb friction sign() [rad/s]; keeps RK4 well behaved.
_COULOMB_EPS = 1e-2


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    w = (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi
    # Float rounding can make the modulo return exactly 2*pi (e.g. just below -pi).
    return np.where(w >= np.pi, w - 2.0 * np.pi, w)


def arm_accel(u: float, theta_dot: float, p: FurutaParams) -> float:
    """Effective arm acceleration after acceleration and velocity saturation."""
    u = min(max(u, -p.a_max), p.a_max)
    if (theta_dot >= p.omega_max and u > 0.0) or (theta_dot <= -p.omega_max and u < 0.0):
        return 0.0
    return u


def _deriv(th, al, thd, ald, u, p: FurutaParams):
    """Scalar time derivative; u is the already-saturated arm acceleration."""
    s, c = math.sin(al), math.cos(al)
    friction = p.b_p * ald + p.c_p * math.tanh(ald / _COULOMB_EPS)
    aldd = (
        -p.m_p * p.l_p * p.r_arm * c * u
        + p.J_p * s * c * thd * thd
        + p.m_p * p.g * p.l_p * s
        - friction
    ) / p.J_p
    return thd, ald, u, aldd


def derivatives(x, u: float, p: FurutaParams) -> np.ndarray:
    """x_dot = f(x, u) for the commanded acceleration u (saturation applied)."""
    th, al, thd, ald = (float(v) for v in x)
    return np.array(_deriv(th, al, thd, ald, arm_accel(float(u), thd, p), p))


def rk4_step(x, u: float, h: float, p: FurutaParams) -> np.ndarray:
    """One RK4 step of length h with the command held constant."""
    th, al, thd, ald = (float(v) for v in x)
    out = _rk4(th, al, thd, ald, float(u), h, p)
    return np.array(out)


def _rk4(th, al, thd, ald, u, h, p):
    k1 = _deriv(th, al, thd, ald, arm_accel(u, thd, p), p)
    t2 = thd + 0.5 * h * k1[2]
    k2 = _deriv(th + 0.5 * h * k1[0], al + 0.5 * h * k1[1], t2, ald + 0.5 * h * k1[3], arm_accel(u, t2, p), p)
    t3 = thd + 0.5 * h * k2[2]
    k3 = _deriv(th + 0.5 * h * k2[0], al + 0.5 * h * k2[1], t3, ald + 0.5 * h * k2[3], arm_accel(u, t3, p), p)
    t4 = thd + h * k3[2]
    k4 = _deriv(th + h * k3[0], al + h * k3[1], t4, ald + h * k3[3], arm_accel(u, t4, p), p)
    h6 = h / 6.0
    th += h6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
    al += h6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    thd += h6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    ald += h6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
    # Hard velocity limit (the saturation logic can overshoot within a substep).
    thd = min(max(thd, -p.omega_max), p.omega_max)
    return th, al, thd, ald


def pendulum_energy(x, p: FurutaParams) -> float:
    """Pendulum energy relative to upright-at-rest (0 upright, -2 m g l hanging).

    Arm kinetic energy and coupling terms are excluded; this is the quantity
    used by energy-based swing-up (Astrom & Furuta 2000). It is conserved when
    the arm is at rest and friction is zero.
    """
    al, ald = float(x[1]), float(x[3])
    return 0.5 * p.J_p * ald**2 + p.m_p * p.g * p.l_p * (math.cos(al) - 1.0)


def linearize_upright(p: FurutaParams) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time (A, B) about x = 0 (upright, arm centred, at rest).

    Coulomb friction (c_p) is non-smooth and deliberately omitted; only the
    viscous term b_p enters A. The simulator's tanh-smoothed Coulomb term would
    otherwise dominate the local Jacobian and give a misleading model.
    """
    J = p.J_p
    A = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, p.m_p * p.g * p.l_p / J, 0.0, -p.b_p / J],
        ]
    )
    B = np.array([[0.0], [0.0], [1.0], [-p.m_p * p.l_p * p.r_arm / J]])
    return A, B


class FurutaSim:
    """Stateful simulator: holds the state and the delayed-command queue.

    Usage:
        sim = FurutaSim(FurutaParams())
        sim.reset([0, np.pi, 0, 0])
        x = sim.step(u)          # advances one control period p.dt
    """

    def __init__(self, params: FurutaParams | None = None):
        self.params = params or FurutaParams()
        self.reset()

    # -- configuration -----------------------------------------------------
    def set_params(self, params: FurutaParams) -> None:
        """Swap parameters (e.g. per-episode domain randomization). Call reset() after."""
        self.params = params

    # -- simulation ----------------------------------------------------------
    def reset(self, x0=None) -> np.ndarray:
        p = self.params
        x0 = np.zeros(4) if x0 is None else np.asarray(x0, dtype=float)
        if x0.shape != (4,):
            raise ValueError(f"state must have shape (4,), got {x0.shape}")
        self._x = tuple(float(v) for v in x0)
        self._k = 0  # substep counter
        self._delay_steps = int(round(p.delay / p.dt_sim))
        self._substeps = p.n_substeps
        self._u_active = 0.0
        self._pending: deque[tuple[int, float]] = deque()
        return self.state

    def step(self, u: float) -> np.ndarray:
        """Issue command u now and integrate one control period."""
        p = self.params
        u = min(max(float(u), -p.a_max), p.a_max)
        self._pending.append((self._k + self._delay_steps, u))
        th, al, thd, ald = self._x
        h = p.dt_sim
        for _ in range(self._substeps):
            while self._pending and self._pending[0][0] <= self._k:
                self._u_active = self._pending.popleft()[1]
            th, al, thd, ald = _rk4(th, al, thd, ald, self._u_active, h, p)
            self._k += 1
        self._x = (th, al, thd, ald)
        return self.state

    # -- accessors -----------------------------------------------------------
    @property
    def state(self) -> np.ndarray:
        return np.array(self._x)

    @property
    def time(self) -> float:
        return self._k * self.params.dt_sim

    @property
    def applied_action(self) -> float:
        """The command currently acting on the arm (after delay)."""
        return self._u_active
