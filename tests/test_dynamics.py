"""Physics sanity tests for the Furuta pendulum simulator (furuta/sim).

Conventions (see furuta/sim/dynamics.py): x = [theta, alpha, theta_dot, alpha_dot],
alpha = 0 upright, alpha = +/-pi hanging; u = commanded arm acceleration.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from furuta.sim import (
    FurutaParams,
    FurutaSim,
    arm_accel,
    derivatives,
    linearize_upright,
    pendulum_energy,
    wrap_angle,
)

HANGING = [0.0, math.pi, 0.0, 0.0]
UPRIGHT = [0.0, 0.0, 0.0, 0.0]


def frictionless(**kw) -> FurutaParams:
    return replace(FurutaParams(), b_p=0.0, c_p=0.0, **kw)


def rollout(sim: FurutaSim, x0, controls) -> np.ndarray:
    """Reset to x0, apply the control sequence, return states (incl. x0)."""
    xs = [sim.reset(x0)]
    for u in controls:
        xs.append(sim.step(u))
    return np.array(xs)


# ---------------------------------------------------------------------------
# 1. Equilibria
# ---------------------------------------------------------------------------
def test_hanging_at_rest_is_equilibrium():
    """Hanging at rest with no input: gravity torque is zero and nothing moves.

    sin(pi) is ~1e-16 in floating point, so allow round-off-level motion.
    """
    xs = rollout(FurutaSim(FurutaParams()), HANGING, [0.0] * 250)  # 5 s
    np.testing.assert_allclose(xs - np.array(HANGING), 0.0, atol=1e-12)


def test_upright_at_rest_stays_put():
    """Upright is an (unstable) exact equilibrium: sin(0) == 0 exactly, so no drift."""
    xs = rollout(FurutaSim(FurutaParams()), UPRIGHT, [0.0] * 25)
    np.testing.assert_array_equal(xs, 0.0)


def test_upright_with_spinning_arm_is_equilibrium():
    """Centrifugal term J sin(a) cos(a) thd^2 vanishes at alpha=0: a constant-speed
    arm leaves the upright pendulum untouched."""
    xs = rollout(FurutaSim(FurutaParams()), [0.0, 0.0, 3.0, 0.0], [0.0] * 25)
    np.testing.assert_array_equal(xs[:, 1], 0.0)
    np.testing.assert_array_equal(xs[:, 3], 0.0)
    np.testing.assert_allclose(xs[:, 2], 3.0)


# ---------------------------------------------------------------------------
# 2-3. Conservation laws
# ---------------------------------------------------------------------------
def test_energy_conserved_without_friction():
    """Arm at rest, b_p = c_p = 0: pendulum energy is a constant of motion."""
    p = frictionless()
    xs = rollout(FurutaSim(p), [0.0, math.pi - 1.0, 0.0, 0.0], [0.0] * 500)  # 10 s
    E = np.array([pendulum_energy(x, p) for x in xs])
    scale = 2 * p.m_p * p.g * p.l_p
    assert np.max(np.abs(E - E[0])) < 1e-8 * scale
    # Sanity: it actually swung (not stuck at the start).
    assert np.ptp(xs[:, 1]) > 1.5


def test_rotating_frame_invariant():
    """Arm spinning at constant w (u=0, theta_ddot=0), no friction.

    Alpha equation: J add = J w^2 s c + m g l s. Multiplying by ad and integrating:
        H = 1/2 J ad^2 + m g l cos(a) - 1/2 J w^2 sin(a)^2 = const.
    pendulum_energy alone is NOT conserved here (the arm does work).
    """
    p = frictionless()
    w = 5.0
    assert w < p.omega_max
    xs = rollout(FurutaSim(p), [0.0, math.pi - 0.8, w, 0.0], [0.0] * 250)  # 5 s
    np.testing.assert_allclose(xs[:, 2], w)  # arm speed stays constant
    al, ald = xs[:, 1], xs[:, 3]
    J, mgl = p.J_p, p.m_p * p.g * p.l_p
    H = 0.5 * J * ald**2 + mgl * np.cos(al) - 0.5 * J * w**2 * np.sin(al) ** 2
    assert np.max(np.abs(H - H[0])) < 1e-8 * mgl
    E = np.array([pendulum_energy(x, p) for x in xs])
    assert np.ptp(E) > 1e-3 * mgl  # the invariant is not trivially the plain energy


# ---------------------------------------------------------------------------
# 4. Small-angle period
# ---------------------------------------------------------------------------
def test_small_angle_period_matches_natural_freq():
    """Small oscillations about hanging have period 2 pi / sqrt(m g l / J_p)."""
    p = frictionless()
    xs = rollout(FurutaSim(p), [0.0, math.pi + 0.01, 0.0, 0.0], [0.0] * 500)
    t = np.arange(len(xs)) * p.dt
    y = wrap_angle(xs[:, 1] - math.pi)
    idx = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
    # Linear interpolation of the zero crossings.
    tc = t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])
    assert len(tc) >= 10
    T_meas = 2.0 * np.mean(np.diff(tc))
    T_theory = 2 * math.pi / p.natural_freq
    assert abs(T_meas / T_theory - 1.0) < 5e-3


# ---------------------------------------------------------------------------
# 5. Friction dissipates
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("b_p,c_p", [(5e-4, 0.0), (0.0, 1e-3), (1e-4, 5e-4)])
def test_friction_dissipates_energy(b_p, c_p):
    """dE/dt = -ad (b ad + c tanh(ad/eps)) <= 0: energy never increases on a free swing."""
    p = replace(FurutaParams(), b_p=b_p, c_p=c_p)
    xs = rollout(FurutaSim(p), [0.0, math.pi - 1.5, 0.0, 0.0], [0.0] * 500)
    E = np.array([pendulum_energy(x, p) for x in xs])
    assert np.all(np.diff(E) <= 1e-12)
    assert E[-1] < E[0] - 0.05 * abs(E[0] - pendulum_energy(HANGING, p))


# ---------------------------------------------------------------------------
# 6. Actuator limits
# ---------------------------------------------------------------------------
def test_acceleration_clipped_at_a_max():
    """A huge command is clipped to a_max: theta_dot = a_max * dt after one step."""
    p = FurutaParams()
    sim = FurutaSim(p)
    sim.reset(HANGING)
    x = sim.step(1e4)
    assert x[2] == pytest.approx(p.a_max * p.dt, rel=1e-9)
    assert sim.applied_action == p.a_max
    sim.reset(HANGING)
    assert sim.step(-1e4)[2] == pytest.approx(-p.a_max * p.dt, rel=1e-9)


def test_arm_accel_helper():
    p = FurutaParams()
    assert arm_accel(1e3, 0.0, p) == p.a_max
    assert arm_accel(-1e3, 0.0, p) == -p.a_max
    assert arm_accel(10.0, p.omega_max, p) == 0.0  # can't speed up past the limit
    assert arm_accel(-10.0, p.omega_max, p) == -10.0  # but can brake
    assert arm_accel(-10.0, -p.omega_max, p) == 0.0
    assert arm_accel(10.0, -p.omega_max, p) == 10.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_velocity_saturation(sign):
    """Max command for 2 s: arm reaches omega_max at t = omega_max/a_max, never exceeds it,
    and theta follows the trapezoidal-velocity profile."""
    p = FurutaParams()
    xs = rollout(FurutaSim(p), HANGING, [sign * p.a_max] * 100)
    assert np.all(np.abs(xs[:, 2]) <= p.omega_max)
    assert xs[-1, 2] == pytest.approx(sign * p.omega_max)
    t_sat = p.omega_max / p.a_max
    theta_expected = 0.5 * p.a_max * t_sat**2 + p.omega_max * (2.0 - t_sat)
    assert xs[-1, 0] == pytest.approx(sign * theta_expected, abs=1e-3)
    # Braking from saturation works.
    sim = FurutaSim(p)
    sim.reset([0.0, math.pi, sign * p.omega_max, 0.0])
    assert abs(sim.step(-sign * p.a_max)[2]) == pytest.approx(p.omega_max - p.a_max * p.dt)


# ---------------------------------------------------------------------------
# 7. Actuation delay
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("delay,active_time", [(0.0, 0.02), (0.01, 0.01), (0.02, 0.0)])
def test_delay_within_one_step(delay, active_time):
    """The command acts for (dt - delay) seconds of the first control step."""
    p = replace(FurutaParams(), delay=delay)
    sim = FurutaSim(p)
    sim.reset(HANGING)
    x = sim.step(10.0)
    assert x[2] == pytest.approx(10.0 * active_time, abs=1e-12)
    assert x[0] == pytest.approx(0.5 * 10.0 * active_time**2, abs=1e-12)
    assert sim.applied_action == (10.0 if active_time > 0 else 0.0)
    assert sim.time == pytest.approx(p.dt)


def test_delay_longer_than_control_step():
    """delay = 30 ms > dt: commands queue up and apply in order, 1.5 steps late."""
    p = replace(FurutaParams(), delay=0.03)
    sim = FurutaSim(p)
    sim.reset(HANGING)
    expected = [  # (command, theta_dot after step, applied_action after step)
        (10.0, 0.0, 0.0),  # nothing has arrived yet
        (-5.0, 0.1, 10.0),  # u=10 arrives at t=30 ms, acts 10 ms
        (0.0, 0.15, -5.0),  # u=10 for 10 ms, then u=-5 (from t=50 ms) for 10 ms
        (0.0, 0.10, 0.0),  # u=-5 for 10 ms, then u=0
        (0.0, 0.10, 0.0),
    ]
    for u, thd, applied in expected:
        x = sim.step(u)
        assert x[2] == pytest.approx(thd, abs=1e-12)
        assert sim.applied_action == applied


# ---------------------------------------------------------------------------
# 8-9. Linearization and coupling sign
# ---------------------------------------------------------------------------
def test_linearize_upright_matches_finite_differences():
    """A = df/dx, B = df/du at x=0, u=0 (central differences of `derivatives`)."""
    p = FurutaParams()
    A, B = linearize_upright(p)
    eps = 1e-6
    A_fd = np.zeros((4, 4))
    for j in range(4):
        dx = np.zeros(4)
        dx[j] = eps
        A_fd[:, j] = (derivatives(dx, 0.0, p) - derivatives(-dx, 0.0, p)) / (2 * eps)
    B_fd = ((derivatives(np.zeros(4), eps, p) - derivatives(np.zeros(4), -eps, p)) / (2 * eps))
    np.testing.assert_allclose(A, A_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(B[:, 0], B_fd, rtol=1e-6, atol=1e-8)
    assert A.shape == (4, 4) and B.shape == (4, 1)


def test_positive_arm_accel_tips_upright_pendulum_negative():
    """Documented convention: the bob lags the arm, so u > 0 makes alpha go negative."""
    p = FurutaParams()
    assert derivatives(UPRIGHT, 10.0, p)[3] < 0
    sim = FurutaSim(p)
    sim.reset(UPRIGHT)
    x = sim.step(10.0)
    assert x[1] < 0 and x[3] < 0
    sim.reset(UPRIGHT)
    x = sim.step(-10.0)
    assert x[1] > 0 and x[3] > 0


# ---------------------------------------------------------------------------
# 10. Integrator convergence
# ---------------------------------------------------------------------------
def test_rk4_converges_with_smaller_substep():
    """Same 2 s sinusoidal input, dt_sim = 1 ms vs 0.25 ms: trajectories agree closely."""
    t = np.arange(100) * 0.02
    controls = 30.0 * np.sin(2 * math.pi * 1.3 * t)
    x0 = [0.0, math.pi - 0.3, 0.0, 0.0]
    xa = rollout(FurutaSim(replace(FurutaParams(), dt_sim=1e-3)), x0, controls)
    xb = rollout(FurutaSim(replace(FurutaParams(), dt_sim=2.5e-4)), x0, controls)
    assert np.ptp(xa[:, 1]) > 0.5  # non-trivial motion
    np.testing.assert_allclose(xa, xb, atol=1e-6)


# ---------------------------------------------------------------------------
# 11. Parameters
# ---------------------------------------------------------------------------
def test_default_params_are_a_uniform_rod():
    p, rod = FurutaParams(), FurutaParams.uniform_rod(0.05, 0.30)
    for f in ("m_p", "L_p", "l_p", "J_p_com"):
        assert getattr(p, f) == pytest.approx(getattr(rod, f))


def test_uniform_rod_geometry():
    """Uniform rod: COM at L/2, J_com = m L^2/12, J_pivot = m L^2/3, w0 = sqrt(3g/2L)."""
    rod = FurutaParams.uniform_rod(0.2, 0.5, b_p=3e-4)
    assert rod.l_p == pytest.approx(0.25)
    assert rod.J_p_com == pytest.approx(0.2 * 0.25 / 12)
    assert rod.J_p == pytest.approx(0.2 * 0.25 / 3)
    assert rod.natural_freq == pytest.approx(math.sqrt(3 * rod.g / (2 * 0.5)))
    assert rod.b_p == 3e-4


def test_perturbed_scales_consistently():
    """Scaling a uniform rod's mass/length gives the same rod as building it scaled."""
    base = replace(FurutaParams.uniform_rod(0.05, 0.30), b_p=2e-4, c_p=1e-3, delay=0.005)
    q = base.perturbed(mass_scale=1.3, length_scale=0.7, friction_scale=1.2)
    rod = FurutaParams.uniform_rod(0.05 * 1.3, 0.30 * 0.7)
    for f in ("m_p", "L_p", "l_p", "J_p_com", "J_p"):
        assert getattr(q, f) == pytest.approx(getattr(rod, f))
    assert q.b_p == pytest.approx(2.4e-4)
    assert q.c_p == pytest.approx(1.2e-3)
    assert q.delay == 0.005  # kept when not overridden
    assert q.r_arm == base.r_arm and q.a_max == base.a_max  # arm/actuator untouched
    assert base.perturbed(delay=0.015).delay == 0.015
    assert base.perturbed() == base


def test_n_substeps():
    assert FurutaParams().n_substeps == 20
    assert replace(FurutaParams(), dt_sim=2.5e-4).n_substeps == 80
    with pytest.raises(ValueError):
        replace(FurutaParams(), dt_sim=0.003).n_substeps
    with pytest.raises(ValueError):
        replace(FurutaParams(), dt_sim=0.05).n_substeps


# ---------------------------------------------------------------------------
# 12. wrap_angle
# ---------------------------------------------------------------------------
def test_wrap_angle_range():
    x = np.random.default_rng(0).uniform(-50, 50, 100_000)
    w = wrap_angle(x)
    assert np.all(w >= -np.pi) and np.all(w < np.pi)
    np.testing.assert_allclose(np.sin(w), np.sin(x), atol=1e-9)
    np.testing.assert_allclose(np.cos(w), np.cos(x), atol=1e-9)
    assert wrap_angle(np.pi) == pytest.approx(-np.pi)
    assert wrap_angle(-np.pi) == pytest.approx(-np.pi)
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)
    assert wrap_angle(0.5) == pytest.approx(0.5)


def test_wrap_angle_just_below_minus_pi():
    """Regression: float round-off in the modulo used to return +pi here."""
    a = np.nextafter(-np.pi, -np.inf)
    assert wrap_angle(a) < np.pi


# ---------------------------------------------------------------------------
# 13. FurutaSim bookkeeping
# ---------------------------------------------------------------------------
def test_reset_validates_shape():
    sim = FurutaSim()
    with pytest.raises(ValueError):
        sim.reset([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sim.reset(np.zeros((2, 2)))
    np.testing.assert_array_equal(sim.reset(), np.zeros(4))
    assert sim.time == 0.0 and sim.applied_action == 0.0


def test_reset_clears_pending_commands():
    """Commands queued before a reset must not leak into the next episode."""
    sim = FurutaSim(replace(FurutaParams(), delay=0.03))
    sim.reset(HANGING)
    sim.step(50.0)
    sim.reset(HANGING)
    x = sim.step(0.0)
    x = sim.step(0.0)
    np.testing.assert_allclose(x, HANGING, atol=1e-12)


def test_set_params_then_reset_uses_new_delay():
    sim = FurutaSim(FurutaParams())
    sim.set_params(replace(FurutaParams(), delay=0.01))
    sim.reset(HANGING)
    assert sim.step(10.0)[2] == pytest.approx(0.1, abs=1e-12)
    sim.set_params(FurutaParams())
    sim.reset(HANGING)
    assert sim.step(10.0)[2] == pytest.approx(0.2, abs=1e-12)
