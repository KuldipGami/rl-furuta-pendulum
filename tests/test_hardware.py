"""Tests for the hardware layer: protocol, SimTransport, HardwareFurutaEnv, sysid, hw_trials.

Everything runs on SimTransport with a VirtualClock (no sleeping, no pyserial).
"""

from __future__ import annotations

import importlib.util
import math
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from furuta.envs import FurutaEnv
from furuta.hardware import HardwareFurutaEnv, SimTransport, VirtualClock
from furuta.hardware import protocol as P
from furuta.hardware.serial_env import EStopError
from furuta.hardware.sim_transport import FirmwareConfig
from furuta.sim.params import FurutaParams

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ready_env(**kw):
    tr = SimTransport(**kw)
    env = HardwareFurutaEnv(tr)
    env.reset(seed=0)
    return env, tr


# --------------------------------------------------------------------------- protocol
def test_crc_check_value():
    assert P.crc16_ccitt(b"123456789") == 0x29B1


def test_frame_layout_matches_firmware():
    # A5 5A | type | seq | len | payload | crc16 LE over type..payload (firmware sendState layout)
    st = P.State(123456, 0.5, -3.0, 1.25, -7.5, P.FLAG_WATCHDOG | P.FLAG_OMEGA_SAT)
    f = P.encode_state(st, seq=7)
    assert len(f) == 28 == P.FRAME_LEN[P.MSG_STATE]
    assert f[:5] == bytes((0xA5, 0x5A, 0x81, 7, 21))
    assert struct.unpack_from("<I", f, 5)[0] == 123456
    assert struct.unpack_from("<ffff", f, 9) == (0.5, -3.0, 1.25, -7.5)
    assert f[25] == P.FLAG_WATCHDOG | P.FLAG_OMEGA_SAT
    assert struct.unpack_from("<H", f, 26)[0] == P.crc16_ccitt(f[2:26])
    a = P.encode_accel(12.5, seq=3)
    assert a[:5] == bytes((0xA5, 0x5A, 0x01, 3, 4)) and len(a) == 11
    assert struct.unpack_from("<f", a, 5)[0] == 12.5


def test_protocol_round_trip_chunked_with_garbage():
    st = P.State(4294967295, -1.0, math.pi - 1e-3, 19.5, -42.0, 0xFF)
    frames = [P.encode_accel(-37.25, 1), P.encode_reset(2, P.RESET_REZERO_ENCODER), P.encode_estop(3),
              P.encode_ping(4), P.encode_stop(5), P.encode_state(st, 6)]
    stream = b"\x00\xa5\x13" + b"".join(fr if i % 2 else b"\xa5" + fr for i, fr in enumerate(frames))
    parser = P.FrameParser()
    got = []
    for i in range(0, len(stream), 3):  # byte-dribbled
        got += parser.feed(stream[i:i + 3])
    assert [(g.type, g.seq) for g in got] == [(P.CMD_ACCEL, 1), (P.CMD_RESET, 2), (P.CMD_ESTOP, 3),
                                              (P.CMD_PING, 4), (P.CMD_STOP, 5), (P.MSG_STATE, 6)]
    assert P.decode_accel(got[0].payload) == -37.25
    assert got[1].payload == bytes((P.RESET_REZERO_ENCODER,))
    back = P.State.unpack(got[5].payload)
    assert back.t_us == st.t_us and back.flags == 0xFF
    assert back.alpha == pytest.approx(st.alpha, abs=1e-6) and back.alpha_dot == -42.0


def test_protocol_rejects_bad_checksum_and_length():
    good = P.encode_accel(1.0, 9)
    for k in range(2, len(good)):  # flip each byte after the sync word
        bad = bytearray(good)
        bad[k] ^= 0x40
        parser = P.FrameParser()
        assert parser.feed(bytes(bad)) == []
        assert parser.errors >= 1 or k == 3  # seq byte flip is caught by the CRC too
    wrong_len = P.encode_frame(P.CMD_ACCEL, 1, b"\x00\x00")  # valid CRC, wrong length for type
    parser = P.FrameParser()
    assert parser.feed(wrong_len + good) == [P.Frame(P.CMD_ACCEL, 9, good[5:9])]
    assert parser.errors == 1
    with pytest.raises(ValueError):
        P.encode_accel(float("nan"), 0)


# --------------------------------------------------------------------------- env on SimTransport
def test_env_checker_passes_on_sim_transport():
    env = HardwareFurutaEnv(SimTransport())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # spec is marked nondeterministic (real hardware); close check would need a no-arg constructor
        check_env(env, skip_render_check=True, skip_close_check=True)
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert {"state", "theta", "alpha", "time", "applied_action", "params"} <= set(info)


def test_matches_furuta_env_rewards():
    env, tr = _ready_env()
    ref = FurutaEnv(init_noise=0.0)
    ref.reset(seed=0)
    t = np.arange(150) * 0.02
    # cosine accelerations: zero-mean arm velocity, bounded arm angle; ~pendulum resonance
    actions = (0.3 * np.cos(2 * np.pi * 1.0 * t) + 0.2 * np.cos(2 * np.pi * 2.3 * t)).astype(np.float32)
    clock0 = tr.clock.now()
    for k, a in enumerate(actions):
        o1, r1, te1, tu1, i1 = env.step(np.array([a]))
        o2, r2, te2, tu2, i2 = ref.step(np.array([a]))
        assert r1 == pytest.approx(r2, abs=1e-4), k
        np.testing.assert_allclose(o1, o2, atol=2e-4)
        assert (te1, tu1) == (te2, tu2)
        assert i1["jitter"] == 0.0 and i1["mcu_dt"] == pytest.approx(0.02)
        assert set(i2) <= set(i1)
    assert tr.clock.now() - clock0 == pytest.approx(150 * 0.02)  # real-time schedule, virtual time
    assert abs(abs(i1["alpha"]) - math.pi) > 0.2  # the pendulum actually swung


def test_truncation_and_termination():
    env, tr = _ready_env()
    env.max_episode_steps = 5
    for _ in range(4):
        assert env.step(np.zeros(1))[3] is False
    assert env.step(np.zeros(1))[3] is True
    env.max_episode_steps = 500
    env.reset(seed=0)
    for _ in range(200):  # full positive acceleration -> arm leaves +-pi
        obs, r, term, trunc, info = env.step(np.ones(1))
        if term:
            break
    assert term and r < -90 and abs(info["theta"]) > math.pi
    assert info["theta"] < FirmwareConfig().theta_limit + 0.5  # firmware wall/stop held it
    obs, info = env.reset(seed=1)  # homes back (slowly) from beyond the limit
    assert abs(info["theta"]) < 1e-6 and info["settled"] and info["flags"] == 0


def test_boot_ignores_motion_until_reset():
    tr = SimTransport()
    env = HardwareFurutaEnv(tr)
    st = env.request(P.CMD_ACCEL, 40.0)
    assert st.has(P.FLAG_BOOT)
    tr.clock.sleep(0.2)
    st = env.request(P.CMD_PING)
    assert st.theta == 0.0 and st.theta_dot == 0.0
    st = env.request(P.CMD_RESET, 0)
    assert st.flags == 0


def test_watchdog_decelerates_to_rest():
    env, tr = _ready_env()
    for _ in range(10):
        env.request(P.CMD_ACCEL, 50.0)
        tr.clock.sleep(0.02)
    st = env.request(P.CMD_ACCEL, 0.0)  # cruise at constant speed
    assert st.theta_dot == pytest.approx(10.0, abs=0.1) and not st.has(P.FLAG_WATCHDOG)
    tr.clock.sleep(0.09)  # < 100 ms since the last frame: still cruising
    assert tr.physical_state[2] == pytest.approx(10.0, abs=0.1)
    tr.clock.sleep(0.05)  # watchdog fired at 100 ms -> ~40 ms of braking at A_MAX
    st = env.request(P.CMD_PING)
    assert st.has(P.FLAG_WATCHDOG) and st.theta_dot == pytest.approx(8.0, abs=0.15)
    tr.clock.sleep(0.5)
    st = env.request(P.CMD_PING)
    assert st.has(P.FLAG_WATCHDOG) and st.theta_dot == pytest.approx(0.0, abs=1e-9)
    st = env.request(P.CMD_ACCEL, 0.0)  # a new command clears the watchdog
    assert not st.has(P.FLAG_WATCHDOG)


def test_estop_latches_and_env_handles_it():
    env, tr = _ready_env()
    env.step(np.ones(1))
    st = env.request(P.CMD_ESTOP)
    assert st.has(P.FLAG_ESTOP)
    tr.clock.sleep(0.2)
    st = env.request(P.CMD_ACCEL, 50.0)  # ignored while latched
    tr.clock.sleep(0.1)
    st = env.request(P.CMD_PING)
    assert st.has(P.FLAG_ESTOP) and st.theta_dot == 0.0
    obs, r, term, trunc, info = env.step(np.ones(1))
    assert term and info["estop"]
    with pytest.raises(EStopError):
        env.reset(seed=0)
    obs, info = env.reset(seed=0, options={"clear_estop": True})
    assert info["flags"] == 0


def test_stop_command_and_corrupt_frames():
    env, tr = _ready_env()
    for _ in range(5):
        env.request(P.CMD_ACCEL, 50.0)
        tr.clock.sleep(0.02)
    st = env.request(P.CMD_STOP)
    assert st.has(P.FLAG_STOP)
    tr.clock.sleep(0.3)
    assert env.request(P.CMD_PING).theta_dot == 0.0
    bad = bytearray(P.encode_accel(30.0, 77))
    bad[6] ^= 0xFF
    n_before = tr.frames_received
    tr.write(bytes(bad))
    assert tr.read(100) == b"" and tr.frames_received == n_before  # no reply, not applied
    st = env.request(P.CMD_PING)
    assert st.has(P.FLAG_RX_ERROR) and st.theta_dot == 0.0
    assert not env.request(P.CMD_PING).has(P.FLAG_RX_ERROR)  # reported once


def test_encoder_quantisation_and_boot_zero():
    cpr = 2400
    tr = SimTransport(init_state=(0.0, math.pi + 0.01, 0.0, 0.0),
                      firmware=FirmwareConfig(encoder_cpr=cpr))
    env = HardwareFurutaEnv(tr)
    st = env.request(P.CMD_PING)
    assert st.alpha == pytest.approx(-math.pi, abs=1e-6) or st.alpha == pytest.approx(math.pi, abs=1e-6)
    env.reset(seed=0)
    for _ in range(20):
        o, *_ , info = env.step(np.array([0.5]))
        k = (info["alpha"] - math.pi) / (2 * math.pi / cpr)
        assert abs(k - round(k)) < 1e-3  # on the encoder grid


def test_esp32_observer_tracks_free_swing():
    """FirmwareConfig.esp32 reports the firmware observer's alpha / alpha_dot, close to the truth."""
    p = FurutaParams.from_json(ROOT / "configs" / "hardware.json")
    fw = FirmwareConfig.esp32(encoder_cpr=2400)
    assert fw.estimator == "observer"
    tr = SimTransport(p, firmware=fw)
    env = HardwareFurutaEnv(tr, params=p)
    env.request(P.CMD_RESET, 0)
    tr.sim.reset([0.0, math.pi + 0.5, 0.0, 0.0])  # released 0.5 rad from hanging (boot zero kept)
    err_a, err_ad = [], []
    for _ in range(100):  # 2 s at 50 Hz
        env.clock.sleep(p.dt)
        st = env.request(P.CMD_PING)
        th, al, thd, ald = (float(v) for v in tr.physical_state)
        err_a.append(abs(math.remainder(st.alpha - al, 2 * math.pi)))
        err_ad.append(abs(st.alpha_dot - ald))
    assert max(err_a[25:]) < 0.02  # converged after 0.5 s
    assert max(err_ad[25:]) < 0.15  # vs peak speed ~5.6 rad/s


# --------------------------------------------------------------------------- scripts
def test_sysid_recovers_synthetic_params():
    sysid = _load_script("sysid")
    true = FurutaParams.uniform_rod(0.05, 0.30, b_p=2e-4, c_p=2e-4)
    t, alpha = sysid.generate_free_swing(true, delta0=1.0, duration=8.0, rate=50.0, cpr=2400)
    fit = sysid.fit_free_swing(t, alpha, dt_sim_max=0.005)
    rep = sysid.physical_report(fit, true.m_p, true.L_p)
    assert fit.omega_n == pytest.approx(true.natural_freq, rel=0.005)
    assert rep["b_p"] == pytest.approx(true.b_p, rel=0.05)
    assert rep["c_p"] == pytest.approx(true.c_p, rel=0.05)
    assert abs(rep["J_rel_error"]) < 0.01
    # a 10 % too long "measured" COM distance is flagged as inconsistent
    rep2 = sysid.physical_report(fit, true.m_p, true.L_p, l_p=0.165)
    assert rep2["J_rel_error"] > 0.05 and rep2["l_p_implied"] == pytest.approx(0.15, rel=0.01)


def test_sysid_record_and_sign_check_on_sim(tmp_path, capsys):
    sysid = _load_script("sysid")
    out = sysid.main(["record", str(tmp_path / "swing.csv"), "--sim", "--duration", "3", "--rate", "50"])
    data = sysid.load_csv(out)
    assert len(data["t"]) == 150 and np.max(np.abs(data["theta"])) == 0.0
    assert np.max(np.abs(sysid.deviation(data["alpha"]))) > 0.5
    fit = sysid.fit_free_swing(data["t"], data["alpha"])
    hw_params = FurutaParams.from_json(Path(__file__).resolve().parents[1] / "configs" / "hardware.json")
    assert fit.omega_n == pytest.approx(hw_params.natural_freq, rel=0.01)  # sysid defaults to the hardware model
    res = sysid.main(["sign-check", "--sim"])
    assert res["ok"]


def test_hw_trials_sim_smoke(tmp_path):
    hw = _load_script("hw_trials")
    out = tmp_path / "run"
    summary = hw.main(["--method", "firmware", "--sim", "--trials", "1", "--max-steps", "60",
                       "--out", str(out)])
    assert summary["n_episodes"] == 1
    rows = (out / "trials.csv").read_text().strip().splitlines()
    assert len(rows) == 2 and rows[0].startswith("trial,seed,success")
    z = np.load(out / "trajectories.npz")
    assert z["trial00_actions"].shape == (60, 1) and z["trial00_jitter"].shape == (60,)
    assert (out / "summary.json").exists()


def test_hw_model_eval_writes_tables(tmp_path):
    ev = _load_script("hw_model_eval")
    ev.main(["--trials", "1", "--methods", "firmware", "--conditions", "nominal", "len12",
             "--workers", "1", "--out", str(tmp_path / "hwm"), "--tables", str(tmp_path / "tab")])
    rows = (tmp_path / "hwm" / "rows.csv").read_text().strip().splitlines()
    assert len(rows) == 3
    tex = (tmp_path / "tab" / "hw_model.tex").read_text()
    assert "Firmware controller" in tex and "Length $\\times1.2$" in tex
    assert "\\newcommand{\\hwFwNom}" in (tmp_path / "tab" / "hw_numbers.tex").read_text()


def test_connect_retries_until_the_mcu_answers():
    """connect() keeps pinging through a dead start (e.g. CP2102 junk after power-up)."""
    from furuta.hardware import HardwareFurutaEnv, SimTransport
    from furuta.sim.params import FurutaParams

    params = FurutaParams()
    tr = SimTransport(params)
    real_write, dropped = tr.write, {"n": 0}

    def lossy_write(data):  # the first 5 requests vanish
        if dropped["n"] < 5:
            dropped["n"] += 1
            return len(data)
        return real_write(data)

    tr.write = lossy_write
    env = HardwareFurutaEnv(tr, params=params)
    st = env.connect(timeout=5.0)
    assert dropped["n"] == 5 and st is not None
