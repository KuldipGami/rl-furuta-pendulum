"""Fast tests for the energy swing-up + LQR baseline (furuta.control.energy_lqr)."""

import math

import numpy as np
import pytest

from furuta.control import EnergySwingUpLQR, balance_metrics, rollout, state_to_obs
from furuta.sim import FurutaParams, linearize_upright


@pytest.fixture(scope="module")
def params():
    return FurutaParams()


def test_lqr_stabilises_discrete_linearisation(params):
    ctrl = EnergySwingUpLQR(params)
    assert ctrl.K.shape == (1, 4)
    eig = np.linalg.eigvals(ctrl.Ad - ctrl.Bd @ ctrl.K)
    assert np.all(np.abs(eig) < 1.0)


def test_zoh_matches_continuous_model(params):
    """Discrete (Ad, Bd) agree with a fine Euler integration of the continuous model."""
    ctrl = EnergySwingUpLQR(params)
    A, B = linearize_upright(params)
    x, u, n = np.array([0.1, 0.05, -0.2, 0.3]), 2.0, 2000
    h = params.dt / n
    xc = x.copy()
    for _ in range(n):
        xc = xc + h * (A @ xc + B[:, 0] * u)
    np.testing.assert_allclose(ctrl.Ad @ x + ctrl.Bd[:, 0] * u, xc, atol=1e-4)


def test_act_shape_dtype_bounds(params):
    ctrl = EnergySwingUpLQR(params)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.uniform([-3, -np.pi, -20, -30], [3, np.pi, 20, 30])
        a = ctrl.act(state_to_obs(x))
        assert a.shape == (1,)
        assert a.dtype == np.float32
        assert -1.0 <= a[0] <= 1.0
        assert ctrl.mode in ("swingup", "lqr")


def test_alpha_recovered_from_sin_cos(params):
    """Upright with alpha = +2pi - 0.05 must be treated like alpha = -0.05."""
    a1 = EnergySwingUpLQR(params).act(state_to_obs([0.0, -0.05, 0.0, 0.0]))
    a2 = EnergySwingUpLQR(params).act(state_to_obs([0.0, 2 * np.pi - 0.05, 0.0, 0.0]))
    np.testing.assert_allclose(a1, a2, atol=1e-6)


def test_lqr_balances_small_upright_perturbation(params):
    ctrl = EnergySwingUpLQR(params)
    tr = rollout(ctrl, params, np.array([0.3, 0.1, -0.5, 0.3]), n_steps=250)
    x = tr["x"]
    assert tr["lqr"].all(), "should stay in LQR mode near upright"
    assert np.max(np.abs(x[:, 1])) < math.radians(15)
    assert np.max(np.abs(x[:, 0])) < params.theta_limit
    # settles: pendulum upright, arm re-centred, at rest
    np.testing.assert_allclose(x[-1], 0.0, atol=0.05)


def test_swingup_from_hanging_nominal(params):
    ctrl = EnergySwingUpLQR(params)
    rng = np.random.default_rng(1)
    for _ in range(2):
        x0 = np.array([0.0, math.pi, 0.0, 0.0]) + rng.uniform(-0.05, 0.05, 4)
        tr = rollout(ctrl, params, x0, n_steps=500)
        m = balance_metrics(tr["x"], params)
        assert m["balanced"], m
        assert not m["arm_limit_exceeded"], m
        assert m["time_to_balance"] < 7.0
        assert m["max_abs_theta_dot"] < params.omega_max
        assert ctrl.mode == "lqr"


def test_unknown_gain_rejected(params):
    with pytest.raises(TypeError):
        EnergySwingUpLQR(params, not_a_gain=1.0)
