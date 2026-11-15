"""Gymnasium environments (simulator- and hardware-backed) and wrappers."""

from gymnasium.envs.registration import register, registry

from .furuta_env import FurutaEnv, compute_reward
from .wrappers import ActionRepeat, DomainRandomization

if "Furuta-v0" not in registry:
    # No max_episode_steps here: FurutaEnv handles truncation itself.
    register(id="Furuta-v0", entry_point="furuta.envs.furuta_env:FurutaEnv")

__all__ = ["FurutaEnv", "compute_reward", "DomainRandomization", "ActionRepeat"]
