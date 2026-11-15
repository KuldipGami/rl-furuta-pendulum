"""Classical baseline: energy-based swing-up + discrete LQR stabilisation.

Swing-up (Astrom & Furuta 2000). For this model (input = arm acceleration u)

    dE/dt = alpha_dot * (-m l r cos(alpha) u + J_p sin(alpha) cos(alpha) theta_dot^2 - b_p alpha_dot)

so, ignoring friction and the centrifugal term, the pendulum energy E rises
when sign(u) = -sign(alpha_dot cos(alpha)). The pumping law is therefore

    u_E = sat_{pump_max * a_max}( k_E * (E - E_target)/(2 m g l) * a_max * sign(alpha_dot cos alpha) )

(E - E_target < 0 below the top, so u opposes alpha_dot cos alpha). On top of
it an arm-centring PD term  u_c = -k_th * theta - k_thd * theta_dot  keeps the
arm well inside its travel limit; capping the pump at pump_max * a_max leaves
the centring term authority. The sum is clipped to +/- a_max. Near the arm
velocity limit the command is additionally shaped so the arm decelerates
before reaching omega_max (the actuator would otherwise silently drop it).

E is computed from the NOMINAL model, so with a mis-modelled pendulum (e.g.
+/-30 % length) "E = 0" no longer means "just reaches the top": a short
pendulum stalls in a limit cycle below the top, a long one is over-pumped.
A model-free self-tuning bias on E_target fixes this (see _adapt_target):
the apex angle gives the true energy exactly, independent of parameters.
Without it (adapt_gain=0) the robustness sweep drops from ~100 % to ~37 %.

Stabilisation: the upright linearisation (A, B) is discretised with a
zero-order hold at the control period dt, and K solves the discrete ARE;
u = -K x with x = [theta, alpha, theta_dot, alpha_dot] (alpha wrapped).

Mode switching uses hysteresis: switch to LQR when |alpha| < catch_angle,
|E| < catch_energy and the pendulum is approaching upright (or nearly still);
fall back to swing-up when |alpha| > release_angle.

The controller's I/O matches the Gymnasium env contract:
    obs    = [theta, sin(alpha), cos(alpha), theta_dot, alpha_dot]
    action = normalised arm acceleration in [-1, 1]  (u = action * a_max)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from furuta.sim.dynamics import linearize_upright
from furuta.sim.params import FurutaParams

DEFAULT_GAINS: dict = {
    # LQR weights on [theta, alpha, theta_dot, alpha_dot] and on u [rad/s^2]
    "Q": (1.0, 50.0, 0.1, 2.0),
    "R": 0.01,
    # swing-up
    "k_energy": 6.0,  # pumping gain (per unit normalised energy error, times a_max)
    "e_target": 0.0,  # target pendulum energy as a fraction of 2 m g l (0 = upright at rest)
    "pump_max": 0.6,  # pumping saturation as a fraction of a_max (rest left for centring)
    "k_theta": 12.0,  # arm-centring P gain [1/s^2]
    "k_theta_dot": 8.0,  # arm-centring D gain [1/s]
    "omega_margin": 0.8,  # start braking the arm at this fraction of omega_max
    # self-tuning energy target (0 disables): corrects model mismatch in E
    "adapt_gain": 1.0,
    "adapt_tol": 0.1,  # adapt only if |E_bottom - target| < adapt_tol
    "bias_limit": 0.5,  # |energy-target bias| cap, fraction of 2 m g l
    # switching (hysteresis)
    "catch_angle": math.radians(15.0),
    "release_angle": math.radians(45.0),
    "catch_energy": 0.03,  # |E| / (2 m g l) below which LQR may engage
    "catch_rate": 1.0,  # |alpha_dot| [rad/s] below which a receding pendulum may still be caught
}


def _zoh(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretisation via the block matrix exponential."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


def lqr_gain(params: FurutaParams, Q, R) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discrete LQR gain K (1x4) for u = -K x, plus the discrete (Ad, Bd)."""
    A, B = linearize_upright(params)
    Ad, Bd = _zoh(A, B, params.dt)
    Q = np.diag(np.asarray(Q, dtype=float)) if np.ndim(Q) == 1 else np.asarray(Q, dtype=float)
    R = np.atleast_2d(np.asarray(R, dtype=float))
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, Ad, Bd


class EnergySwingUpLQR:
    """Energy-based swing-up with arm centring, handing over to discrete LQR."""

    def __init__(self, params: FurutaParams | None = None, **gains):
        self.params = params or FurutaParams()
        unknown = set(gains) - set(DEFAULT_GAINS)
        if unknown:
            raise TypeError(f"unknown gain(s): {sorted(unknown)}")
        self.gains = {**DEFAULT_GAINS, **gains}
        for k, v in self.gains.items():
            setattr(self, k, v)
        self.K, self.Ad, self.Bd = lqr_gain(self.params, self.Q, self.R)
        p = self.params
        self._e_scale = 2.0 * p.m_p * p.g * p.l_p  # energy of hanging-at-rest
        self.reset()

    def reset(self) -> None:
        self.mode = "swingup"
        self.e_bias = 0.0  # learned correction to the energy target (persists only within an episode)
        self._prev = None  # previous (alpha, alpha_dot) for apex / crossing detection
        self._e_bottom = None  # energy estimate at the last bottom crossing

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def obs_to_state(obs) -> np.ndarray:
        th, s, c, thd, ald = (float(v) for v in np.asarray(obs).reshape(-1)[:5])
        return np.array([th, math.atan2(s, c), thd, ald])

    def energy(self, x) -> float:
        """Pendulum energy normalised by 2 m g l (0 upright at rest, -1 hanging)."""
        p = self.params
        al, ald = x[1], x[3]
        return (0.5 * p.J_p * ald**2 + p.m_p * p.g * p.l_p * (math.cos(al) - 1.0)) / self._e_scale

    def _adapt_target(self, x) -> None:
        """Model-free correction of the energy target during swing-up.

        The energy estimate uses the nominal J_p and m g l, so with a
        mis-modelled pendulum E = 0 no longer means "just reaches the top".
        At an apex (alpha_dot changes sign in the upper half-plane) the true
        normalised energy is known exactly, (cos(alpha) - 1) / 2, independent
        of the parameters: if the pendulum fell short of the catch region the
        target is raised by the shortfall -- but only when the estimate at
        the preceding bottom crossing already said "target reached" (otherwise
        the shortfall is just the pumping still in progress). If it swings
        through upright without being caught, the target is lowered by the
        estimated excess.
        """
        if self._prev is None or self.adapt_gain <= 0.0:
            return
        al0, ald0 = self._prev
        al, ald = x[1], x[3]
        target = self.e_target + self.e_bias
        if math.cos(al) < 0.0 and al0 * al < 0.0:  # bottom crossing (alpha wraps at +/-pi)
            self._e_bottom = self.energy(x)
            return
        settled = self._e_bottom is not None and abs(self._e_bottom - target) < self.adapt_tol
        if settled and math.cos(al) > 0.0 and ald0 * ald < 0.0 and abs(al) > self.catch_angle:
            shortfall = 0.5 * (1.0 - math.cos(al)) - 0.5 * (1.0 - math.cos(self.catch_angle))
            self.e_bias += self.adapt_gain * max(shortfall, 0.0)
        elif abs(al) < 0.5 * math.pi and al0 * al < 0.0 and abs(al0 - al) < math.pi:
            # passing upright uncaught: the estimate there is (almost) pure kinetic energy
            self.e_bias -= self.adapt_gain * max(self.energy(x), 0.0)
        self.e_bias = float(np.clip(self.e_bias, -self.bias_limit, self.bias_limit))

    def _update_mode(self, x) -> None:
        al = abs(x[1])
        if self.mode == "swingup":
            # catch only a pendulum that is approaching upright (or nearly still there)
            approaching = x[1] * x[3] <= 0.0 or abs(x[3]) < self.catch_rate
            if al < self.catch_angle and abs(self.energy(x)) < self.catch_energy and approaching:
                self.mode = "lqr"
        elif al > self.release_angle:
            self.mode = "swingup"

    def swingup_accel(self, x) -> float:
        p = self.params
        th, al, thd, ald = x
        e_err = self.energy(x) - (self.e_target + self.e_bias)
        direction = ald * math.cos(al)
        sgn = 1.0 if direction > 0 else (-1.0 if direction < 0 else 0.0)
        u_max = self.pump_max * p.a_max
        u_pump = float(np.clip(self.k_energy * e_err * p.a_max * sgn, -u_max, u_max))
        u = u_pump - self.k_theta * th - self.k_theta_dot * thd
        # Velocity shaping: never push the arm further once it is near omega_max.
        w_soft = self.omega_margin * p.omega_max
        if thd > w_soft:
            u = min(u, -p.a_max * (thd - w_soft) / (p.omega_max - w_soft))
        elif thd < -w_soft:
            u = max(u, p.a_max * (-thd - w_soft) / (p.omega_max - w_soft))
        return u

    def lqr_accel(self, x) -> float:
        return float(-(self.K @ x)[0])

    # -- policy --------------------------------------------------------------
    def act_state(self, x) -> float:
        """Physical arm acceleration [rad/s^2] for full state x (alpha any branch)."""
        x = np.asarray(x, dtype=float).copy()
        x[1] = (x[1] + math.pi) % (2.0 * math.pi) - math.pi
        self._update_mode(x)
        if self.mode == "swingup":
            self._adapt_target(x)
        self._prev = (x[1], x[3])
        u = self.lqr_accel(x) if self.mode == "lqr" else self.swingup_accel(x)
        return float(np.clip(u, -self.params.a_max, self.params.a_max))

    def act(self, obs) -> np.ndarray:
        """Normalised action in [-1, 1], shape (1,), float32."""
        u = self.act_state(self.obs_to_state(obs))
        return np.array([np.clip(u / self.params.a_max, -1.0, 1.0)], dtype=np.float32)

    __call__ = act


# -- evaluation helpers (shared by tests and scripts/check_baseline.py) ---------
def state_to_obs(x) -> np.ndarray:
    """[theta, alpha, theta_dot, alpha_dot] -> env observation layout."""
    th, al, thd, ald = (float(v) for v in x)
    return np.array([th, math.sin(al), math.cos(al), thd, ald], dtype=np.float32)


def rollout(controller, params: FurutaParams, x0, n_steps: int = 500) -> dict:
    """Run `controller.act` on FurutaSim for n_steps control periods.

    Returns arrays: t [n+1], x [n+1, 4], action [n] (normalised), lqr [n] (bool).
    """
    from furuta.sim.dynamics import FurutaSim  # local import keeps module light

    sim = FurutaSim(params)
    x = sim.reset(x0)
    controller.reset()
    xs, acts, modes = [x], [], []
    for _ in range(n_steps):
        a = float(controller.act(state_to_obs(x))[0])
        acts.append(a)
        modes.append(getattr(controller, "mode", "") == "lqr")
        x = sim.step(a * params.a_max)
        xs.append(x)
    return {
        "t": np.arange(n_steps + 1) * params.dt,
        "x": np.array(xs),
        "action": np.array(acts),
        "lqr": np.array(modes),
    }


def balance_metrics(x: np.ndarray, params: FurutaParams, angle_tol: float = math.radians(10.0),
                    hold_time: float = 3.0) -> dict:
    """Success = |alpha| < angle_tol continuously for >= hold_time.

    time_to_balance is the start of the first such window (None if never).
    """
    al = np.abs((x[:, 1] + math.pi) % (2.0 * math.pi) - math.pi)
    need = int(round(hold_time / params.dt))
    run = 0
    t_bal = None
    for k, ok in enumerate(al < angle_tol):
        run = run + 1 if ok else 0
        if run >= need:
            t_bal = (k - need + 1) * params.dt
            break
    max_theta = float(np.max(np.abs(x[:, 0])))
    return {
        "balanced": t_bal is not None,
        "time_to_balance": t_bal,
        "max_abs_theta": max_theta,
        "max_abs_theta_dot": float(np.max(np.abs(x[:, 2]))),
        "arm_limit_exceeded": max_theta > params.theta_limit,
        "success": t_bal is not None and max_theta <= params.theta_limit,
    }
