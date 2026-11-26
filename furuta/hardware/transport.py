"""Byte transports and clocks for the hardware env.

A *transport* is any object with ``write(data: bytes)`` and ``read(n) -> bytes``
(``read`` returns whatever is available, possibly ``b""`` after a short
timeout; it must not block indefinitely). Optional: ``close()`` and
``reset_input_buffer()``.

A *clock* has ``now() -> float`` (seconds, monotonic) and ``sleep_until(t)``.
``RealClock`` is wall time; ``VirtualClock`` only advances when slept on, which
lets ``SimTransport`` run the whole stack faster than real time.
"""

from __future__ import annotations

import time
from typing import Protocol


class Transport(Protocol):
    def write(self, data: bytes) -> int | None: ...

    def read(self, n: int) -> bytes: ...


class RealClock:
    """Wall clock with a precise sleep (coarse ``time.sleep`` + short spin)."""

    def __init__(self, spin_s: float = 0.0015):
        self.spin_s = spin_s

    def now(self) -> float:
        return time.perf_counter()

    def sleep_until(self, t: float) -> None:
        while True:
            rem = t - time.perf_counter()
            if rem <= 0.0:
                return
            if rem > self.spin_s:
                time.sleep(rem - self.spin_s)

    def sleep(self, dt: float) -> None:
        self.sleep_until(self.now() + dt)


class VirtualClock:
    """Simulated time: ``sleep`` advances ``now`` instantly (time acceleration)."""

    def __init__(self, t0: float = 0.0):
        self._t = float(t0)

    def now(self) -> float:
        return self._t

    def sleep_until(self, t: float) -> None:
        if t > self._t:
            self._t = float(t)

    def sleep(self, dt: float) -> None:
        if dt > 0:
            self._t += float(dt)


class SerialTransport:
    """USB serial link to the MCU via pyserial (imported lazily: ``uv add pyserial``).

    ``read(n)`` returns immediately with what is buffered, or waits at most
    ``timeout`` seconds for the first byte.
    """

    def __init__(self, port: str, baud: int = 921600, timeout: float = 0.02,
                 boot_wait: float = 2.0):
        try:
            import serial  # pyserial
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("SerialTransport needs pyserial: run `uv add pyserial`") from e
        self.ser = serial.Serial(port, baudrate=baud, timeout=timeout, write_timeout=0.1)
        # Opening the port toggles DTR, which resets most Arduino boards (and
        # ESP32 dev boards via the auto-program circuit): wait for the boot.
        if boot_wait > 0:
            time.sleep(boot_wait)
            self._drain_until_quiet()
        self.ser.reset_input_buffer()

    def _drain_until_quiet(self, window: float = 0.1, max_bytes: int = 1000, limit: float = 6.0) -> None:
        """Discard input until a ``window`` brings fewer than ``max_bytes`` (or ``limit`` s pass).

        On the CP2102 ESP32 board, the first open after a pause returns ~1 MB of junk
        for ~2.5 s, more than the UART could carry, so it comes from the USB/driver side.
        Requests sent during it are lost.
        """
        t_end = time.monotonic() + limit
        while time.monotonic() < t_end:
            t_w = time.monotonic() + window
            got = 0
            while time.monotonic() < t_w:
                got += len(self.ser.read(65536))
            if got < max_bytes:
                return

    def write(self, data: bytes) -> int:
        n = self.ser.write(data)
        self.ser.flush()
        return n

    def read(self, n: int) -> bytes:
        waiting = self.ser.in_waiting
        if waiting:
            return self.ser.read(min(n, waiting))
        first = self.ser.read(1)  # blocks up to `timeout`
        if not first:
            return b""
        extra = min(n - 1, self.ser.in_waiting)
        return first + (self.ser.read(extra) if extra > 0 else b"")

    def reset_input_buffer(self) -> None:
        self.ser.reset_input_buffer()

    def close(self) -> None:
        if self.ser.is_open:
            self.ser.close()
