"""Robustness sweeps over pendulum mass / length / friction and actuation delay.

Every configuration is evaluated with the same ``seed`` (common random
numbers), so differences between rows come from the parameters, not from
different initial states.
"""

from __future__ import annotations

import csv
import itertools
import math
from typing import Any, Callable, Iterable, Sequence

from .evaluate import evaluate

_KEYS = ("mass_scale", "length_scale", "friction_scale", "delay")


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def robustness_configs(
    base_params: Any,
    mass_scales: Sequence[float] = (0.7, 1.0, 1.3),
    length_scales: Sequence[float] = (0.7, 1.0, 1.3),
    friction_scales: Sequence[float] = (0.7, 1.0, 1.3),
    delays: Sequence[float] = (0.0, 0.01, 0.02),
    full_factorial: bool = False,
) -> list[dict[str, Any]]:
    """List of configurations ``{mass_scale, length_scale, friction_scale, delay, sweep}``.

    One-at-a-time (default): one nominal row (scales 1.0, delay =
    ``base_params.delay``) followed by, for each factor in the order
    mass, length, friction, delay, every non-nominal value with the other
    factors at nominal. With the defaults that is 1 + 2 + 2 + 2 + 2 = 9 rows.
    ``full_factorial=True``: the Cartesian product (81 rows by default),
    ``sweep = "factorial"``.
    """
    nominal = (1.0, 1.0, 1.0, float(base_params.delay))
    grids = [list(map(float, g)) for g in (mass_scales, length_scales, friction_scales, delays)]
    if full_factorial:
        combos = [(c, "factorial") for c in itertools.product(*grids)]
    else:
        combos = [(nominal, "nominal")]
        for i, name in enumerate(("mass", "length", "friction", "delay")):
            for v in grids[i]:
                if _close(v, nominal[i]):
                    continue
                cfg = list(nominal)
                cfg[i] = v
                combos.append((tuple(cfg), name))
    seen: list[tuple] = []
    out = []
    for cfg, sweep in combos:
        if any(all(_close(a, b) for a, b in zip(cfg, s)) for s in seen):
            continue
        seen.append(cfg)
        out.append({**dict(zip(_KEYS, cfg)), "sweep": sweep})
    return out


def robustness_grid(
    policy: Any,
    env_fn: Callable[[Any], Any],
    base_params: Any,
    mass_scales: Sequence[float] = (0.7, 1.0, 1.3),
    length_scales: Sequence[float] = (0.7, 1.0, 1.3),
    friction_scales: Sequence[float] = (0.7, 1.0, 1.3),
    delays: Sequence[float] = (0.0, 0.01, 0.02),
    n_episodes: int = 20,
    seed: int = 0,
    full_factorial: bool = False,
    **eval_kwargs: Any,
) -> list[dict[str, Any]]:
    """Evaluate ``policy`` on perturbed dynamics; one dict row per configuration.

    ``env_fn(params)`` must build an env for the given ``FurutaParams``; the
    params are ``base_params.perturbed(mass_scale, length_scale,
    friction_scale, delay)``. Each row holds the four factors, ``sweep``
    (which factor was varied, ``"nominal"`` or ``"factorial"``) and the
    ``EvalResult.summary()`` entries. Extra keyword arguments go to
    :func:`evaluate`. Envs with a ``close()`` method are closed afterwards.
    """
    rows = []
    for cfg in robustness_configs(
        base_params, mass_scales, length_scales, friction_scales, delays, full_factorial
    ):
        params = base_params.perturbed(
            mass_scale=cfg["mass_scale"],
            length_scale=cfg["length_scale"],
            friction_scale=cfg["friction_scale"],
            delay=cfg["delay"],
        )
        env = env_fn(params)
        try:
            result = evaluate(policy, env, n_episodes=n_episodes, seed=seed, **eval_kwargs)
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        rows.append({**cfg, **result.summary()})
    return rows


def write_rows_csv(rows: Iterable[dict[str, Any]], path: str) -> None:
    """Write dict rows to CSV (no pandas). Columns = union of keys in first-seen order."""
    rows = list(rows)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)
