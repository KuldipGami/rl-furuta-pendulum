"""Hardware model loading, the ported firmware controller, and sysid -> params."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from furuta.control.firmware_controller import FirmwareController, pole_placement_gains
from furuta.envs import FurutaEnv
from furuta.eval import evaluate
from furuta.sim import FurutaParams, compose_pendulum, load_params

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_compose_pendulum_matches_uniform_rod_and_point_mass():
    rod = FurutaParams.uniform_rod(0.02, 0.1)
    c = compose_pendulum([{"rod": [0.02, 0.1]}])
    assert c["l_p"] == pytest.approx(rod.l_p) and c["J_p_com"] == pytest.approx(rod.J_p_com)
    pm = compose_pendulum([{"point": [0.01, 0.2]}])
    assert pm["l_p"] == pytest.approx(0.2) and pm["J_p_com"] == pytest.approx(0.0, abs=1e-15)
    with pytest.raises(ValueError):
        compose_pendulum([{"blob": [1, 1]}])


def test_hardware_json_loads_and_is_plausible():
    p = load_params(ROOT / "configs" / "hardware.json")
    assert p.r_arm == pytest.approx(0.0505)
    assert 80 < p.a_gravity < 200  # period 0.44-0.70 s
    assert load_params(None) == FurutaParams()


def test_from_json_rejects_unknown_keys(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"r_arm": 0.1, "_note": "ok", "typo_key": 1}))
    with pytest.raises(ValueError, match="typo_key"):
        FurutaParams.from_json(f)


def test_pole_placement_gives_requested_poles():
    import numpy as np

    a, b = 130.0, 0.67
    k1, k2, k3, k4 = pole_placement_gains(a, b, (-4, -6, -20, -25))
    # x = [th, al, thd, ald]; th'' = u, al'' = a al + b u, u = K x
    A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, a, 0, 0]], float)
    B = np.array([0, 0, 1, b], float)
    K = np.array([k1, k3, k2, k4])
    eig = np.sort(np.linalg.eigvals(A + np.outer(B, K)).real)
    assert eig == pytest.approx([-25, -20, -6, -4], abs=1e-6)


def test_firmware_controller_swings_up_hardware_model():
    p = replace(load_params(ROOT / "configs" / "hardware.json"), a_max=400.0)
    r = evaluate(FirmwareController(p), FurutaEnv(p), n_episodes=3)
    assert r.success_rate == 1.0 and r.violation_rate == 0.0


def test_sysid_fit_writes_params_with_same_dynamics(tmp_path):
    import sysid

    true = load_params(ROOT / "configs" / "hardware.json")
    t, alpha = sysid.generate_free_swing(true, delta0=1.0, duration=8.0, rate=100.0, cpr=None)
    fit = sysid.fit_free_swing(t, alpha)
    out = sysid.write_fitted_params(fit, true, tmp_path / "m.json")
    m = load_params(out)
    assert m.a_gravity == pytest.approx(true.a_gravity, rel=0.01)
    assert m.r_arm == true.r_arm and m.a_max == true.a_max
    # arm coupling m l r / J is fixed by omega_n: same as the true pendulum
    assert m.m_p * m.l_p * m.r_arm / m.J_p == pytest.approx(true.m_p * true.l_p * true.r_arm / true.J_p, rel=0.01)
    assert not math.isnan(m.b_p)
