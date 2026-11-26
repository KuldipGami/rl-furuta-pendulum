"""SimTransport: a byte-level emulation of the Furuta MCU on top of FurutaSim.

It speaks the real binary protocol (``furuta.hardware.protocol``): frames
written to it are parsed and CRC-checked exactly as the firmware does, and the
replies are real ``MSG_STATE`` frames. The firmware's motion logic is mirrored
at the firmware's 1 kHz velocity-loop rate (one physics substep, dt_sim):

* boot: motion ignored (driver disabled) until the first CMD_RESET;
* CMD_ACCEL: clipped to A_MAX, integrated into the arm velocity, which
  saturates at OMEGA_MAX (FurutaSim's actuator model);
* watchdog: no valid frame for ``watchdog_s`` -> decelerate to rest at A_MAX;
* CMD_STOP: decelerate to rest at A_MAX (cleared by the next CMD_ACCEL);
* arm limit: beyond +/-theta_limit, outward motion is braked at fault_decel
  and ARM_LIMIT latches; while latched, |omega| <= recovery_omega;
* CMD_ESTOP: latched; emulated as braking at fault_decel (the real firmware
  stops stepping at once and disables the driver, so the arm coasts);
* CMD_RESET: zero the arm angle, stop, clear latched faults, re-arm.

Physics time follows ``self.clock``. With the default ``VirtualClock`` the
caller's sleeps advance simulated time instantly, so tests run much faster
than real time; with a ``RealClock`` it behaves like a live device.

With the default (exact) sensing and zero delay, a HardwareFurutaEnv on a
SimTransport reproduces FurutaEnv's trajectories up to float32 rounding of the
protocol fields. Optional realism: encoder quantisation (``encoder_cpr``) with
the firmware's sliding-window alpha_dot estimator, and FurutaParams.delay.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from furuta.sim.dynamics import FurutaSim, wrap_angle
from furuta.sim.params import FurutaParams

from . import protocol as P
from .transport import VirtualClock


@dataclass(frozen=True)
class FirmwareConfig:
    """Python mirror of the firmware CONFIG block (defaults match the sketch)."""

    a_max: float = 50.0  # A_MAX [rad/s^2]
    omega_max: float = 20.0  # OMEGA_MAX [rad/s]
    theta_limit: float = 3.6  # THETA_LIMIT [rad] (> env's pi, so the env terminates first)
    fault_decel: float = 200.0  # FAULT_DECEL [rad/s^2]
    recovery_omega: float = 2.0  # RECOVERY_OMEGA [rad/s] while ARM_LIMIT is latched
    watchdog_s: float = 0.1  # WATCHDOG_MS / 1000
    encoder_cpr: int | None = None  # ENC_CPR (counts/rev after 4x); None = exact angle
    vel_window: int = 20  # VEL_WINDOW: alpha_dot window in velocity-loop ticks (dt_sim)
    # "window": alpha / alpha_dot from the latest count and a vel_window difference;
    # "observer": FurutaRL.ino's model-based observer (observerUpdate, needs encoder_cpr)
    estimator: str = "window"
    obs_w: float = 60.0  # OBS_W [rad/s]
    obs_a: float | None = None  # compiled PEND_A (m g l / J); None = the true model's value

    @classmethod
    def esp32(cls, encoder_cpr: int | None = 2400, obs_a: float | None = None) -> "FirmwareConfig":
        """The limits and state estimator of Hardware/FurutaRL/FurutaRL.ino.

        alpha / alpha_dot come from the firmware's model-based observer (OBS_W = 60) run on
        the quantized encoder, with the compiled PEND_A ``obs_a`` (None = the true value).
        Not reproduced: E-stop disables the driver at once instead of braking.
        """
        return cls(a_max=400.0, omega_max=25.0, theta_limit=math.pi, fault_decel=400.0,
                   recovery_omega=2.0, watchdog_s=0.1, encoder_cpr=encoder_cpr,
                   estimator="observer" if encoder_cpr else "window", obs_a=obs_a)


class SimTransport:
    def __init__(
        self,
        params: FurutaParams | None = None,
        init_state=(0.0, math.pi, 0.0, 0.0),
        firmware: FirmwareConfig | None = None,
        clock=None,
    ):
        self.params = params or FurutaParams()
        p = self.params
        self.fw = firmware or FirmwareConfig(a_max=p.a_max, omega_max=p.omega_max)
        self.h = p.dt_sim
        # Physics at the firmware loop rate: one FurutaSim step == one substep.
        # Its a_max is raised so fault braking can exceed A_MAX; normal
        # commands are clipped to fw.a_max here before reaching the sim.
        sub = replace(p, dt=p.dt_sim, a_max=max(p.a_max, self.fw.a_max, self.fw.fault_decel),
                      omega_max=self.fw.omega_max)
        self.sim = FurutaSim(sub)
        self.clock = clock if clock is not None else VirtualClock()
        self.frames_received = 0
        self.power_cycle(init_state)

    # ------------------------------------------------------------------ device state
    def power_cycle(self, init_state=None) -> None:
        """Emulate an MCU reset: arm not armed, encoder zeroed at the current angle (= pi)."""
        x0 = self.sim.state if init_state is None else init_state
        self.sim.reset(list(x0))
        self._k = 0
        self._t_start = self.clock.now()
        self._latched = P.FLAG_BOOT
        self._cmd = 0.0
        self._last_rx = self._t_start
        self._watchdog = False
        self._stop = False
        self._accel_clip = False
        self._omega_sat = False
        self._rx_error = False
        self._theta_off = 0.0
        self._alpha_ref = float(self.sim.state[1])  # boot: the hanging pendulum reads alpha = pi
        self._parser = P.FrameParser()
        self._tx = bytearray()
        self._counts: deque[int] = deque(maxlen=self.fw.vel_window + 1)
        self._counts.append(self._count(self._alpha_ref))
        self._obs_reset(0.0)

    # firmware observer, in d = alpha - pi (= -psi):  d'' = -a sin d + b cos d u
    def _obs_reset(self, d: float) -> None:
        self._obs_d, self._obs_dd = d, 0.0

    def _obs_update(self, d_meas: float, u: float) -> None:
        fw, h = self.fw, self.h
        a = fw.obs_a if fw.obs_a is not None else self.params.a_gravity
        b = self.params.r_arm * a / self.params.g  # pendB = ARM_RADIUS * PEND_A / GRAVITY
        d, dd = self._obs_d, self._obs_dd
        d += dd * h
        dd += (-a * math.sin(d) + b * math.cos(d) * u) * h
        e = d_meas - d
        self._obs_d = d + 2.0 * 0.8 * fw.obs_w * h * e
        self._obs_dd = dd + fw.obs_w * fw.obs_w * h * e

    @property
    def flags(self) -> int:
        f = self._latched
        if self._watchdog:
            f |= P.FLAG_WATCHDOG
        if self._stop:
            f |= P.FLAG_STOP
        if self._omega_sat:
            f |= P.FLAG_OMEGA_SAT
        if self._accel_clip:
            f |= P.FLAG_ACCEL_CLIP
        if self._rx_error:
            f |= P.FLAG_RX_ERROR
        return f

    @property
    def physical_state(self):
        """True simulator state [theta, alpha, theta_dot, alpha_dot] (not what the MCU reports)."""
        return self.sim.state

    @property
    def device_time(self) -> float:
        return self._k * self.h

    # ------------------------------------------------------------------ transport API
    def write(self, data: bytes) -> int:
        self._advance()
        errors_before = self._parser.errors
        for fr in self._parser.feed(bytes(data)):
            self.frames_received += 1
            self._last_rx = self.clock.now()
            self._handle(fr)
            self._tx += P.encode_state(self._report(), fr.seq)
            self._rx_error = False
        if self._parser.errors > errors_before:
            self._rx_error = True
        return len(data)

    def read(self, n: int) -> bytes:
        self._advance()
        out = bytes(self._tx[:n])
        del self._tx[:n]
        return out

    def reset_input_buffer(self) -> None:
        self._tx.clear()

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------ internals
    def _handle(self, fr: P.Frame) -> None:
        if fr.type == P.CMD_ACCEL:
            if self._latched & (P.FLAG_BOOT | P.FLAG_ESTOP):
                return  # not armed / E-stopped: motion commands ignored
            a = P.decode_accel(fr.payload)
            if not math.isfinite(a):
                self._rx_error = True
                return
            amax = self.fw.a_max
            self._accel_clip = abs(a) > amax
            self._cmd = min(max(a, -amax), amax)
            self._watchdog = False
            self._stop = False
        elif fr.type == P.CMD_RESET:
            th, al, _, ald = (float(v) for v in self.sim.state)
            self.sim.reset([th, al, 0.0, ald])  # firmware sets omega = 0 at once
            self._theta_off = th
            if fr.payload[0] & P.RESET_REZERO_ENCODER:
                shift = (al - self._alpha_ref) if self.fw.encoder_cpr else 0.0
                self._alpha_ref = al
                self._counts.clear()
                self._counts.append(self._count(al))
                self._obs_d -= shift  # firmware: obsPsi -= dPsi (keeps the speed estimate)
            self._latched = 0
            self._cmd = 0.0
            self._watchdog = self._stop = self._accel_clip = False
        elif fr.type == P.CMD_ESTOP:
            self._latched |= P.FLAG_ESTOP
            self._cmd = 0.0
        elif fr.type == P.CMD_STOP:
            self._stop = True
        # CMD_PING: nothing to do

    def _count(self, alpha_phys: float) -> int:
        cpr = self.fw.encoder_cpr
        return int(round((alpha_phys - self._alpha_ref) * cpr / (2 * math.pi))) if cpr else 0

    def _advance(self) -> None:
        target = int(math.floor((self.clock.now() - self._t_start) / self.h + 1e-6))
        while self._k < target:
            self._substep()

    @staticmethod
    def _brake(thd: float, decel: float, h: float) -> float:
        return -math.copysign(min(decel, abs(thd) / h), thd) if thd else 0.0

    def _substep(self) -> None:
        fw, h = self.fw, self.h
        th, _, thd, _ = (float(v) for v in self.sim.state)
        th_rep = th - self._theta_off
        t = self._t_start + self._k * h
        if not self._latched & (P.FLAG_BOOT | P.FLAG_ESTOP) and t - self._last_rx > fw.watchdog_s:
            self._watchdog = True
        lim = fw.recovery_omega if self._latched & P.FLAG_ARM_LIMIT else fw.omega_max
        if self._latched & (P.FLAG_BOOT | P.FLAG_ESTOP):
            u = self._brake(thd, fw.fault_decel, h)
        elif abs(th_rep) >= fw.theta_limit and thd * th_rep > 0:
            self._latched |= P.FLAG_ARM_LIMIT
            u = self._brake(thd, fw.fault_decel, h)
        elif self._watchdog or self._stop:
            u = self._brake(thd, fw.a_max, h)
        elif self._latched & P.FLAG_ARM_LIMIT or abs(th_rep) >= fw.theta_limit:
            w = min(max(thd + self._cmd * h, -lim), lim)
            if abs(th_rep) >= fw.theta_limit and w * th_rep > 0:
                w = 0.0  # no creeping outward beyond the limit
            u = min(max((w - thd) / h, -fw.fault_decel), fw.fault_decel)
        else:
            u = self._cmd  # FurutaSim applies the OMEGA_MAX saturation (same as FurutaEnv)
        self.sim.step(u)
        self._k += 1
        u_real = (float(self.sim.state[2]) - thd) / h  # lastU: the realised arm acceleration
        self._omega_sat = abs(float(self.sim.state[2])) >= lim - 1e-9
        if fw.encoder_cpr:
            self._counts.append(self._count(float(self.sim.state[1])))
            if fw.estimator == "observer":
                self._obs_update(self._counts[-1] * 2 * math.pi / fw.encoder_cpr, u_real)

    def _report(self) -> P.State:
        th, al, thd, ald = (float(v) for v in self.sim.state)
        cpr = self.fw.encoder_cpr
        if cpr and self.fw.estimator == "observer":
            alpha = float(wrap_angle(math.pi + self._obs_d))
            ald = self._obs_dd
        elif cpr:
            res = 2 * math.pi / cpr
            alpha = float(wrap_angle(math.pi + self._counts[-1] * res))
            n = len(self._counts) - 1
            ald = (self._counts[-1] - self._counts[0]) * res / (n * self.h) if n else 0.0
        else:
            alpha = float(wrap_angle(math.pi + al - self._alpha_ref))
        t_us = int(round(self._k * self.h * 1e6)) & 0xFFFFFFFF
        return P.State(t_us, th - self._theta_off, alpha, thd, ald, self.flags)
