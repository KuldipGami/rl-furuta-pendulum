"""HardwareFurutaEnv: the FurutaEnv contract on the real pendulum (or a SimTransport).

Same observation/action spaces, reward (``compute_reward`` from FurutaEnv),
termination (|theta| > theta_limit, -100), truncation (500 steps) and info keys
(``state, theta, alpha, time, applied_action, params``) as
``furuta.envs.FurutaEnv``, plus timing diagnostics:

    info["flags"]          MCU status bits (see protocol.FLAG_*)
    info["jitter"]         observation request time - scheduled tick [s]
    info["policy_latency"] time between the previous observation and this command [s]
    info["cmd_rtt"]        round trip of the CMD_ACCEL request [s]
    info["mcu_dt"]         MCU time between consecutive observations [s] (ideal: dt)
    info["overrun"]        True if the caller missed the tick (schedule re-anchored)
    info["estop"]          True if the MCU reports a latched E-stop (episode terminated)

Real-time loop, one ``step(action)`` per control period dt (50 Hz)::

    obs_k taken at tick k --> policy --> step(a_k):
        send CMD_ACCEL(a_k * a_max) immediately (read its reply)
        sleep until tick k+1
        send CMD_PING, read state -> obs_{k+1}

The MCU applies each command the moment it arrives; the policy's compute
time therefore acts as actuation delay (covered by the 0-20 ms delay range of
domain randomisation).

reset() (see ``ResetConfig``):
    1. if the MCU just booted, CMD_RESET arms it (zero = where the arm is now);
       a latched E-stop raises unless ``options={"clear_estop": True}``
       (the arm was free, so put it back on the centre mark first);
    2. PD-home the arm to theta = 0 at low speed while actively damping the
       pendulum with the arm (u = k * alpha_dot * cos(alpha) removes energy);
    3. wait until arm and pendulum are at rest (hanging) for ``settle_time``
       (timeout -> warning, info["settled"] = False);
    4. CMD_RESET re-zeros the arm angle (optionally the encoder) and the
       episode starts.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

from furuta.envs.furuta_env import (
    _ALPHA_DOT_BOUND,
    _THETA_BOUND,
    TERMINATION_PENALTY,
    compute_reward,
)
from furuta.sim.dynamics import wrap_angle
from furuta.sim.params import FurutaParams

from . import protocol as P
from .transport import RealClock


class HardwareTimeoutError(RuntimeError):
    """The MCU did not answer (after retries)."""


class EStopError(RuntimeError):
    """The MCU reports a latched E-stop."""


@dataclass(frozen=True)
class ResetConfig:
    home_kp: float = 4.0  # arm-centring P gain [1/s^2]
    home_kd: float = 4.0  # arm-centring D gain [1/s]
    damp_gain: float = 4.0  # pendulum damping u = damp_gain * alpha_dot * cos(alpha) [1/s]
    home_accel: float = 15.0  # |a| cap while homing [rad/s^2]
    home_omega: float = 2.0  # |theta_dot| cap while homing [rad/s]
    theta_tol: float = 0.02  # [rad]
    theta_dot_tol: float = 0.05  # [rad/s]
    alpha_tol: float = math.radians(3.0)  # |alpha - pi| [rad]
    alpha_dot_tol: float = 0.05  # [rad/s]
    settle_time: float = 1.0  # all tolerances met continuously for this long [s]
    timeout: float = 30.0  # give up settling after this long [s] (warn, then start anyway)
    rezero_encoder: bool = False  # CMD_RESET also re-zeros the encoder (hanging := pi)


class HardwareFurutaEnv(gym.Env):
    metadata = {"render_modes": [], "render_fps": 50}

    def __init__(
        self,
        transport,
        params: FurutaParams | None = None,
        clock=None,
        max_episode_steps: int | None = 500,
        upright_vel_penalty: float = 0.0,
        reset_config: ResetConfig | None = None,
        reply_timeout: float = 0.05,
        retries: int = 2,
        stop_on_terminate: bool = True,
    ):
        super().__init__()
        self.transport = transport
        self._params = params or FurutaParams()
        if clock is None:
            clock = getattr(transport, "clock", None) or RealClock()
        self.clock = clock
        self.max_episode_steps = max_episode_steps
        self.upright_vel_penalty = float(upright_vel_penalty)
        self.reset_config = reset_config or ResetConfig()
        self.reply_timeout = float(reply_timeout)
        self.retries = int(retries)
        self.stop_on_terminate = stop_on_terminate
        self.render_mode = None
        dt = self._params.dt
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / dt))}
        # Real hardware is not reproducible from a seed: tell the env checker.
        self.spec = EnvSpec("FurutaHardware-v0", entry_point="furuta.hardware.serial_env:HardwareFurutaEnv",
                            nondeterministic=True)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        thd_bound = max(50.0, 2.0 * self._params.omega_max)
        high = np.array([_THETA_BOUND, 1.0, 1.0, thd_bound, _ALPHA_DOT_BOUND], dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self._parser = P.FrameParser()
        self._seq = 0
        self.rx_timeouts = 0
        self._st: P.State | None = None
        self._steps = 0
        self._time = 0.0
        self._last_accel = 0.0
        self._deadline = 0.0
        self._obs_wall = 0.0

    # ------------------------------------------------------------------ params
    @property
    def params(self) -> FurutaParams:
        return self._params

    def set_params(self, params: FurutaParams) -> None:
        """Only a_max, theta_limit, dt, omega_max matter on hardware (reward/limits)."""
        self._params = params

    # ------------------------------------------------------------------ low level I/O
    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFF
        return self._seq

    def request(self, msg_type: int, value: float | int | None = None) -> P.State:
        """Send one command and return the MCU's state reply (matched by seq)."""
        for _ in range(self.retries + 1):
            seq = self._next_seq()
            if msg_type == P.CMD_ACCEL:
                frame = P.encode_accel(float(value), seq)
            elif msg_type == P.CMD_RESET:
                frame = P.encode_reset(seq, int(value or 0))
            else:
                frame = P.encode_frame(msg_type, seq)
            self.transport.write(frame)
            t_end = self.clock.now() + self.reply_timeout
            while True:
                data = self.transport.read(64)
                if data:
                    for fr in self._parser.feed(data):
                        if fr.type == P.MSG_STATE and fr.seq == seq:
                            return P.State.unpack(fr.payload)
                    continue
                if self.clock.now() >= t_end:
                    break
                self.clock.sleep(2e-4)  # also advances a VirtualClock, so this terminates
            self.rx_timeouts += 1
        raise HardwareTimeoutError(f"no reply to message type 0x{msg_type:02x} "
                                   f"after {self.retries + 1} attempts")

    def connect(self, timeout: float = 10.0) -> P.State:
        """PING until the MCU answers (a fresh port can swallow the first requests).

        After a power-up, the first open of the CP2102 port can return junk for longer
        than SerialTransport drains; one PING with retries is then not enough.
        """
        t_end = self.clock.now() + float(timeout)
        while True:
            try:
                return self.request(P.CMD_PING)
            except HardwareTimeoutError:
                if self.clock.now() >= t_end:
                    raise
                if hasattr(self.transport, "reset_input_buffer"):
                    self.transport.reset_input_buffer()
                self._parser.reset()

    def estop(self) -> None:
        """Fire-and-forget E-stop (sent 3x; does not wait for a reply)."""
        for _ in range(3):
            try:
                self.transport.write(P.encode_estop(self._next_seq()))
            except Exception:  # noqa: BLE001 - best effort
                pass

    def clear_estop(self) -> P.State:
        """Clear a latched E-stop. Put the arm back on its centre mark first!"""
        return self.request(P.CMD_RESET, 0)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        if options.get("params") is not None:
            self.set_params(options["params"])
        if options.get("state") is not None:
            warnings.warn("HardwareFurutaEnv cannot set the initial state; ignoring options['state']",
                          stacklevel=2)
        cfg = self.reset_config
        st = self.request(P.CMD_PING)
        if st.has(P.FLAG_ESTOP):
            if not options.get("clear_estop"):
                raise EStopError("E-stop latched: return the arm to its centre mark, then call "
                                 "env.clear_estop() or reset(options={'clear_estop': True})")
            st = self.request(P.CMD_RESET, 0)
        elif st.has(P.FLAG_BOOT):
            st = self.request(P.CMD_RESET, 0)  # arm the driver; zero = current arm position

        settled, settle_s = self._home_and_settle(cfg)
        if not settled:
            warnings.warn(f"pendulum did not settle within {cfg.timeout:.0f} s; starting anyway",
                          stacklevel=2)
        opts = P.RESET_REZERO_ENCODER if cfg.rezero_encoder else 0
        st = self.request(P.CMD_RESET, opts)
        self._obs_wall = self._deadline = self.clock.now()
        self._st = st
        self._steps = 0
        self._time = 0.0
        self._last_accel = 0.0
        info = self._info(st)
        info.update(settled=settled, settle_s=settle_s)
        return self._obs(st), info

    def _home_and_settle(self, cfg: ResetConfig) -> tuple[bool, float]:
        dt = self._params.dt
        need = max(1, int(round(cfg.settle_time / dt)))
        ok_ticks, t0 = 0, self.clock.now()
        tick = t0
        while True:
            st = self.request(P.CMD_PING)
            if st.has(P.FLAG_ESTOP):
                raise EStopError("E-stop during reset")
            th, al, thd, ald = st.theta, st.alpha, st.theta_dot, st.alpha_dot
            u = -cfg.home_kp * th - cfg.home_kd * thd + cfg.damp_gain * ald * math.cos(al)
            u = min(max(u, -cfg.home_accel), cfg.home_accel)
            w = min(max(thd + u * dt, -cfg.home_omega), cfg.home_omega)
            u = (w - thd) / dt
            self.request(P.CMD_ACCEL, u)
            still = (abs(th) < cfg.theta_tol and abs(thd) < cfg.theta_dot_tol
                     and abs(float(wrap_angle(al - math.pi))) < cfg.alpha_tol
                     and abs(ald) < cfg.alpha_dot_tol)
            ok_ticks = ok_ticks + 1 if still else 0
            elapsed = self.clock.now() - t0
            if ok_ticks >= need:
                return True, elapsed
            if elapsed > cfg.timeout:
                return False, elapsed
            tick += dt
            self.clock.sleep_until(tick)

    def step(self, action):
        p = self._params
        dt = p.dt
        a_norm = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        accel = a_norm * p.a_max

        t_cmd = self.clock.now()
        policy_latency = t_cmd - self._obs_wall
        nxt = self._deadline + dt
        overrun = t_cmd >= nxt
        if overrun:  # missed the tick: re-anchor so the command still acts for ~dt
            nxt = t_cmd + dt
        cmd_st = self.request(P.CMD_ACCEL, accel)
        cmd_rtt = self.clock.now() - t_cmd
        self.clock.sleep_until(nxt)
        t_req = self.clock.now()
        st = self.request(P.CMD_PING)
        self._obs_wall = self.clock.now()
        self._deadline = nxt

        prev = self._st
        mcu_dt = ((st.t_us - prev.t_us) & 0xFFFFFFFF) * 1e-6 if prev is not None else float("nan")
        self._time += mcu_dt if prev is not None else dt
        self._st = st
        self._steps += 1
        self._last_accel = float(np.clip(accel, -p.a_max, p.a_max))

        estop = st.has(P.FLAG_ESTOP) or cmd_st.has(P.FLAG_ESTOP)
        reward = compute_reward(st.theta, st.alpha, a_norm, st.alpha_dot, self.upright_vel_penalty)
        terminated = bool(abs(st.theta) > p.theta_limit or st.has(P.FLAG_ARM_LIMIT))
        if terminated:
            reward += TERMINATION_PENALTY
        terminated = terminated or estop
        truncated = bool(self.max_episode_steps is not None and self._steps >= self.max_episode_steps)
        if terminated and self.stop_on_terminate and not estop:
            try:
                self.request(P.CMD_STOP)
            except HardwareTimeoutError:
                pass

        info = self._info(st)
        info.update(jitter=t_req - nxt, policy_latency=policy_latency, cmd_rtt=cmd_rtt,
                    mcu_dt=mcu_dt, overrun=bool(overrun), estop=bool(estop))
        return self._obs(st), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ helpers
    def _obs(self, st: P.State) -> np.ndarray:
        obs = np.array([st.theta, math.sin(st.alpha), math.cos(st.alpha), st.theta_dot, st.alpha_dot],
                       dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _info(self, st: P.State) -> dict[str, Any]:
        alpha = float(wrap_angle(st.alpha))
        return {
            "state": np.array([st.theta, alpha, st.theta_dot, st.alpha_dot]),
            "theta": float(st.theta),
            "alpha": alpha,
            "time": float(self._time),
            "applied_action": float(self._last_accel),
            "params": self._params,
            "flags": int(st.flags),
        }

    def close(self):
        try:
            self.request(P.CMD_STOP)
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass
        close = getattr(self.transport, "close", None)
        if callable(close):
            close()
