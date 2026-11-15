"""Binary serial protocol between the PC and the Furuta microcontroller.

Single source of truth on the Python side; must match
``hardware/firmware/furuta_controller/furuta_controller.ino`` byte for byte
(see the protocol table in ``hardware/README.md``).

Frame (all multi-byte fields little-endian)::

    +------+------+------+-----+-----+-----------------+-----------+
    | 0xA5 | 0x5A | type | seq | len | payload[len]    | crc16 (LE)|
    +------+------+------+-----+-----+-----------------+-----------+

* ``crc16`` = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection,
  no final XOR) over ``type, seq, len, payload``.
* ``seq`` is chosen by the PC; the MCU echoes it in the state packet it sends
  in reply, so the PC can match replies to requests and drop stale ones.
* ``len`` <= :data:`MAX_PAYLOAD`; each message type has a fixed length.

The MCU only talks when spoken to: every valid PC->MCU frame is answered with
exactly one ``MSG_STATE`` frame (request/reply, no streaming).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

SYNC = b"\xa5\x5a"
HEADER_LEN = 5  # sync(2) + type + seq + len
CRC_LEN = 2
MAX_PAYLOAD = 32

# PC -> MCU
CMD_ACCEL = 0x01  # float32 arm acceleration [rad/s^2]
CMD_RESET = 0x02  # uint8 options: zero arm position, stop, clear latched faults, enable driver
CMD_ESTOP = 0x03  # no payload: stop immediately, disable driver, latch ESTOP
CMD_PING = 0x04  # no payload: just reply with the state
CMD_STOP = 0x05  # no payload: decelerate to rest at A_MAX, keep position (cleared by next CMD_ACCEL)
# MCU -> PC
MSG_STATE = 0x81

# CMD_RESET option bits
RESET_REZERO_ENCODER = 0x01  # also re-zero the encoder so the current pendulum angle reads alpha = pi

# MSG_STATE flag bits
FLAG_BOOT = 0x01  # not armed yet: motion ignored until the first CMD_RESET (driver disabled)
FLAG_ESTOP = 0x02  # E-stop latched (CMD_ESTOP or button); driver disabled; cleared by CMD_RESET
FLAG_ARM_LIMIT = 0x04  # |theta| exceeded THETA_LIMIT (latched); cleared by CMD_RESET
FLAG_WATCHDOG = 0x08  # no command for WATCHDOG_MS: decelerating / stopped; cleared by CMD_ACCEL
FLAG_STOP = 0x10  # CMD_STOP active; cleared by CMD_ACCEL
FLAG_OMEGA_SAT = 0x20  # arm velocity at OMEGA_MAX (or recovery limit)
FLAG_ACCEL_CLIP = 0x40  # last CMD_ACCEL was clipped to A_MAX
FLAG_RX_ERROR = 0x80  # >= 1 corrupt/unknown frame received since the previous state packet

FLAG_NAMES = {
    FLAG_BOOT: "BOOT",
    FLAG_ESTOP: "ESTOP",
    FLAG_ARM_LIMIT: "ARM_LIMIT",
    FLAG_WATCHDOG: "WATCHDOG",
    FLAG_STOP: "STOP",
    FLAG_OMEGA_SAT: "OMEGA_SAT",
    FLAG_ACCEL_CLIP: "ACCEL_CLIP",
    FLAG_RX_ERROR: "RX_ERROR",
}

_STATE_FMT = struct.Struct("<IffffB")  # t_us, theta, alpha, theta_dot, alpha_dot, flags
STATE_LEN = _STATE_FMT.size  # 21
_ACCEL_FMT = struct.Struct("<f")

PAYLOAD_LEN = {
    CMD_ACCEL: 4,
    CMD_RESET: 1,
    CMD_ESTOP: 0,
    CMD_PING: 0,
    CMD_STOP: 0,
    MSG_STATE: STATE_LEN,
}

FRAME_LEN = {t: HEADER_LEN + n + CRC_LEN for t, n in PAYLOAD_LEN.items()}


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (check value for b"123456789" is 0x29B1)."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def flag_names(flags: int) -> list[str]:
    return [name for bit, name in FLAG_NAMES.items() if flags & bit]


# --------------------------------------------------------------------------- encoding
def encode_frame(msg_type: int, seq: int, payload: bytes = b"") -> bytes:
    if not 0 <= msg_type <= 0xFF or not 0 <= seq <= 0xFF:
        raise ValueError("type and seq must fit in one byte")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload too long ({len(payload)} > {MAX_PAYLOAD})")
    body = bytes((msg_type, seq, len(payload))) + payload
    return SYNC + body + struct.pack("<H", crc16_ccitt(body))


def encode_accel(accel: float, seq: int) -> bytes:
    """CMD_ACCEL with the PHYSICAL arm acceleration in rad/s^2."""
    a = float(accel)
    if not math.isfinite(a):
        raise ValueError(f"non-finite acceleration {accel!r}")
    return encode_frame(CMD_ACCEL, seq, _ACCEL_FMT.pack(a))


def encode_reset(seq: int, options: int = 0) -> bytes:
    return encode_frame(CMD_RESET, seq, bytes((options & 0xFF,)))


def encode_estop(seq: int) -> bytes:
    return encode_frame(CMD_ESTOP, seq)


def encode_ping(seq: int) -> bytes:
    return encode_frame(CMD_PING, seq)


def encode_stop(seq: int) -> bytes:
    return encode_frame(CMD_STOP, seq)


@dataclass(frozen=True)
class State:
    """Decoded MSG_STATE payload (angles in rad, alpha wrapped, 0 = upright)."""

    t_us: int
    theta: float
    alpha: float
    theta_dot: float
    alpha_dot: float
    flags: int

    def pack(self) -> bytes:
        return _STATE_FMT.pack(
            self.t_us & 0xFFFFFFFF, self.theta, self.alpha, self.theta_dot, self.alpha_dot,
            self.flags & 0xFF,
        )

    @classmethod
    def unpack(cls, payload: bytes) -> "State":
        if len(payload) != STATE_LEN:
            raise ValueError(f"state payload must be {STATE_LEN} bytes, got {len(payload)}")
        return cls(*_STATE_FMT.unpack(payload))

    def has(self, flag: int) -> bool:
        return bool(self.flags & flag)


def encode_state(state: State, seq: int) -> bytes:
    return encode_frame(MSG_STATE, seq, state.pack())


def decode_accel(payload: bytes) -> float:
    return _ACCEL_FMT.unpack(payload)[0]


# --------------------------------------------------------------------------- decoding
@dataclass(frozen=True)
class Frame:
    type: int
    seq: int
    payload: bytes


class FrameParser:
    """Incremental frame decoder with resynchronisation (same framing rules as the firmware).

    ``feed(data)`` returns every complete, CRC-valid frame of a known type and
    the expected length. Corrupt frames are dropped and counted in
    ``errors``; the parser then rescans from the byte after the bad sync.
    """

    def __init__(self, known_types: dict[int, int] | None = None):
        self._buf = bytearray()
        self.known = PAYLOAD_LEN if known_types is None else known_types
        self.errors = 0

    def feed(self, data: bytes) -> list[Frame]:
        self._buf.extend(data)
        out: list[Frame] = []
        buf = self._buf
        while True:
            i = buf.find(SYNC)
            if i < 0:
                # keep a trailing 0xA5 that may start the next sync word
                if buf and buf[-1] == SYNC[0]:
                    del buf[:-1]
                else:
                    buf.clear()
                break
            if i:
                del buf[:i]
            if len(buf) < HEADER_LEN:
                break
            msg_type, seq, n = buf[2], buf[3], buf[4]
            if n > MAX_PAYLOAD or self.known.get(msg_type) != n:
                self.errors += 1
                del buf[:1]
                continue
            total = HEADER_LEN + n + CRC_LEN
            if len(buf) < total:
                break
            body = bytes(buf[2 : HEADER_LEN + n])
            (crc,) = struct.unpack_from("<H", buf, HEADER_LEN + n)
            if crc != crc16_ccitt(body):
                self.errors += 1
                del buf[:1]
                continue
            out.append(Frame(msg_type, seq, bytes(buf[HEADER_LEN : HEADER_LEN + n])))
            del buf[:total]
        return out

    def reset(self) -> None:
        self._buf.clear()
