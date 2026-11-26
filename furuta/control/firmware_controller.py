"""Python port of the swing-up + balance controller in Hardware/InvertedPendulum/InvertedPendulum.ino.

That firmware swings up and balances the real pendulum. Running the same logic, with
the same constants, in the simulator checks the hardware model and gives a classical
baseline that exists on both sides of the sim-to-real gap.

Conventions. The firmware measures the stick angle psi from hanging (positive toward
the arm's forward direction); the simulator uses alpha = 0 upright, so
psi = pi - alpha and psi_dot = -alpha_dot (see the derivation in the firmware port of
Hardware/FurutaRL). The arm angle and the commanded arm acceleration are the same.

The firmware runs at 1 kHz on the true commanded arm velocity and an observer's
stick estimate. Here it acts on the simulator state at the env's control rate, so
evaluate it with a small dt (e.g. ``dt=0.001``) to match the firmware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from furuta.sim import FurutaParams, wrap_angle


@dataclass
class FirmwareControllerConfig:
    """Constants from the top of InvertedPendulum.ino (same names, same defaults)."""

    u_max: float = 400.0  # U_MAX [rad/s^2]
    poles: tuple[float, float, float, float] = (-4.0, -6.0, -20.0, -25.0)
    catch_deg: float = 20.0
    fall_deg: float = 40.0
    energy_target: float = 2.2
    swing_kc: float = 30.0
    swing_kcd: float = 12.0
    swing_accel: float = 150.0


def pole_placement_gains(a: float, b: float, poles) -> tuple[float, float, float, float]:
    """computeGains(): u = K1 th + K2 thd + K3 al + K4 ald for th'' = u, al'' = a al + b u."""
    c = [1.0, 0.0, 0.0, 0.0, 0.0]
    for p in poles:
        for i in range(4, 0, -1):
            c[i] -= p * c[i - 1]
    k1 = c[4] / a
    k2 = c[3] / a
    k4 = -(c[1] + k2) / b
    k3 = -(c[2] + a + k1) / b
    return k1, k2, k3, k4


class FirmwareController:
    """Stateful SWING / BALANCE controller; call ``reset()`` before each episode.

    ``act(obs)`` takes the FurutaEnv observation ``[theta, sin a, cos a, theta_dot, alpha_dot]``
    and returns the normalized action ``u / params.a_max`` (clipped to [-1, 1] by the env,
    so give the env ``a_max >= cfg.u_max`` to let it use the firmware's full range).

    ``pend_a`` is the firmware's calibrated m g l / J; by default the model's exact value.
    """

    def __init__(self, params: FurutaParams, cfg: FirmwareControllerConfig | None = None, pend_a: float | None = None):
        self.params = params
        self.cfg = cfg or FirmwareControllerConfig()
        self.a = params.a_gravity if pend_a is None else float(pend_a)
        self.b = params.r_arm * self.a / params.g  # pendB = ARM_RADIUS * a / g
        self.K = pole_placement_gains(self.a, self.b, self.cfg.poles)
        self.reset()

    def reset(self) -> None:
        self.mode = "SWING"

    def act(self, obs) -> np.ndarray:
        th, s, c, thd, ald = (float(x) for x in np.asarray(obs).reshape(-1)[:5])
        alpha = math.atan2(s, c)
        psi = float(wrap_angle(math.pi - alpha))
        psid = -ald
        al_fw = float(wrap_angle(psi - math.pi))  # firmware "alpha": 0 upright, = -alpha
        cfg = self.cfg
        energy = psid * psid / (2.0 * self.a) + 1.0 - math.cos(psi)

        if self.mode == "BALANCE" and abs(al_fw) > math.radians(cfg.fall_deg):
            self.mode = "SWING"
        if self.mode == "SWING" and abs(al_fw) < math.radians(cfg.catch_deg):
            self.mode = "BALANCE"

        if self.mode == "SWING":
            sdir = -psid * math.cos(psi)
            if energy < 0.02 and abs(psid) < 0.3:
                u = cfg.swing_accel  # kick
            else:
                u = min(cfg.swing_accel, cfg.swing_accel * 3.0 * max(0.0, cfg.energy_target - energy))
                u = u if sdir > 0 else -u
            u += -cfg.swing_kc * th - cfg.swing_kcd * thd
            u = min(max(u, -1.5 * cfg.swing_accel), 1.5 * cfg.swing_accel)
        else:
            k1, k2, k3, k4 = self.K
            u = k1 * th + k2 * thd + k3 * al_fw + k4 * psid
        u = min(max(u, -cfg.u_max), cfg.u_max)
        return np.array([u / self.params.a_max], dtype=np.float32)

    __call__ = act
