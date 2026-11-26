"""Hardware interface: microcontroller firmware protocol, transports and the serial-backed env.

Firmware: ``Hardware/FurutaRL/FurutaRL.ino`` on the real pendulum (an older, never-flashed
version for a hypothetical build is in ``hardware/firmware/``).
pyserial is only needed for ``SerialTransport`` (``uv add pyserial``).
"""

from .protocol import FrameParser, State
from .serial_env import EStopError, HardwareFurutaEnv, HardwareTimeoutError, ResetConfig
from .sim_transport import FirmwareConfig, SimTransport
from .transport import RealClock, SerialTransport, VirtualClock

__all__ = [
    "EStopError",
    "FirmwareConfig",
    "FrameParser",
    "HardwareFurutaEnv",
    "HardwareTimeoutError",
    "RealClock",
    "ResetConfig",
    "SerialTransport",
    "SimTransport",
    "State",
    "VirtualClock",
]
