"""Physical and simulation parameters for the Furuta pendulum.

All defaults are PLACEHOLDERS for a small desktop build (NEMA 17 driving a
~15 cm arm, ~30 cm aluminium-rod pendulum). Replace them with measurements
from the real hardware (mass on a scale, lengths with calipers, friction from
free-swing decay) as soon as they are available.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class FurutaParams:
    # --- physics ---------------------------------------------------------
    g: float = 9.81  # gravity [m/s^2]
    r_arm: float = 0.15  # arm length: motor axis -> pendulum joint [m]
    m_p: float = 0.05  # pendulum mass [kg]
    L_p: float = 0.30  # pendulum total length [m]
    l_p: float = 0.15  # pivot -> pendulum centre of mass [m]
    J_p_com: float = 0.05 * 0.30**2 / 12.0  # pendulum inertia about its COM [kg m^2]
    b_p: float = 1.0e-4  # pendulum viscous friction [N m s/rad]
    c_p: float = 0.0  # pendulum Coulomb friction [N m]

    # --- actuator (stepper, commanded in arm acceleration) ----------------
    a_max: float = 50.0  # |arm angular acceleration| limit [rad/s^2]
    omega_max: float = 20.0  # |arm angular velocity| limit [rad/s] (check vs motor torque curve)
    theta_limit: float = math.pi  # arm travel limit [rad]; env terminates beyond this

    # --- timing ----------------------------------------------------------
    dt: float = 0.02  # control period [s] (50 Hz)
    dt_sim: float = 0.001  # physics integration step [s] (RK4)
    delay: float = 0.0  # actuation delay [s] (0-0.02 for robustness / DR)

    # ---------------------------------------------------------------------
    @property
    def J_p(self) -> float:
        """Pendulum inertia about its pivot [kg m^2]."""
        return self.J_p_com + self.m_p * self.l_p**2

    @property
    def n_substeps(self) -> int:
        n = round(self.dt / self.dt_sim)
        if n < 1 or not math.isclose(n * self.dt_sim, self.dt, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"dt={self.dt} must be an integer multiple of dt_sim={self.dt_sim}")
        return n

    @property
    def natural_freq(self) -> float:
        """Small-oscillation angular frequency about the hanging position [rad/s]."""
        return math.sqrt(self.m_p * self.g * self.l_p / self.J_p)

    @property
    def a_gravity(self) -> float:
        """m g l / J_p [1/s^2]: what the hardware firmware calibrates from the swing period."""
        return self.natural_freq**2

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_json(cls, path: str | Path) -> "FurutaParams":
        """Load parameters from a JSON file (keys starting with "_" are comments).

        The pendulum may be given either directly (m_p, L_p, l_p, J_p_com) or as
        a ``"pendulum"`` list of parts, each a uniform rod ``{"rod": [mass, length]}``
        hanging from the pivot or a point mass ``{"point": [mass, distance]}``.
        """
        raw = json.loads(Path(path).read_text())
        data = {k: v for k, v in raw.items() if not k.startswith("_")}
        parts = data.pop("pendulum", None)
        if parts is not None:
            data.update(compose_pendulum(parts))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path}: unknown parameter(s) {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def uniform_rod(cls, m_p: float, L_p: float, **kwargs) -> "FurutaParams":
        """Pendulum modelled as a uniform slender rod of mass m_p and length L_p."""
        return cls(m_p=m_p, L_p=L_p, l_p=L_p / 2.0, J_p_com=m_p * L_p**2 / 12.0, **kwargs)

    def perturbed(
        self,
        mass_scale: float = 1.0,
        length_scale: float = 1.0,
        friction_scale: float = 1.0,
        delay: float | None = None,
    ) -> "FurutaParams":
        """Return a copy with the pendulum's mass/length/friction scaled.

        Used for domain randomization and robustness tests (proposal: +/-30 %
        on mass, length and friction; 0-20 ms delay). Inertia about the COM
        scales as m * L^2 so the pendulum geometry stays self-consistent.
        """
        return replace(
            self,
            m_p=self.m_p * mass_scale,
            L_p=self.L_p * length_scale,
            l_p=self.l_p * length_scale,
            J_p_com=self.J_p_com * mass_scale * length_scale**2,
            b_p=self.b_p * friction_scale,
            c_p=self.c_p * friction_scale,
            delay=self.delay if delay is None else delay,
        )


def compose_pendulum(parts: list[dict]) -> dict:
    """Mass, COM distance and inertias of a pendulum built from rods and point masses.

    Every part hangs from the pivot: ``{"rod": [m, L]}`` is a uniform rod from the
    pivot to distance L, ``{"point": [m, d]}`` a point mass at distance d.
    Returns FurutaParams fields m_p, l_p, J_p_com and L_p (the longest part).
    """
    m = ml = J = 0.0
    L = 0.0
    for part in parts:
        ((kind, (mi, di)),) = part.items()
        if kind == "rod":
            m, ml, J, L = m + mi, ml + mi * di / 2.0, J + mi * di**2 / 3.0, max(L, di)
        elif kind == "point":
            m, ml, J, L = m + mi, ml + mi * di, J + mi * di**2, max(L, di)
        else:
            raise ValueError(f"unknown pendulum part {kind!r} (use 'rod' or 'point')")
    if m <= 0:
        raise ValueError("pendulum needs positive mass")
    l = ml / m
    return {"m_p": m, "l_p": l, "J_p_com": J - m * l**2, "L_p": L}


def load_params(path: str | Path | None) -> FurutaParams:
    """FurutaParams from a JSON file, or the simulation defaults when ``path`` is None."""
    return FurutaParams() if path is None else FurutaParams.from_json(path)
