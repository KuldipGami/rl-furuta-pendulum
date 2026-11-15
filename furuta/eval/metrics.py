"""Method-agnostic metrics: balance success, time to balance, learning efficiency.

Conventions (shared by every method, keep them fixed for the report)
--------------------------------------------------------------------
``alphas`` is the sequence of wrapped pendulum angles ``[a_0, a_1, ..., a_N]``
where ``a_0`` comes from ``reset()`` and ``a_k`` is observed after the k-th
``step()``.  Sample ``a_k`` therefore sits at time ``t_k = k * dt``.

A sample is *upright* when ``|wrap(a_k)| <= threshold`` (inclusive; NaN counts
as not upright).  A run of consecutive upright samples ``a_i .. a_j`` covers
the time span ``(j - i) * dt`` (the pendulum was observed upright at both
endpoints).  The episode is a **success** if some run spans at least
``hold_s``, i.e. it contains ``n_hold + 1`` samples with
``n_hold = ceil(hold_s / dt)`` (computed with a small tolerance so that
``3.0 / 0.02`` gives exactly 150).  With ``dt = 0.02`` that is 151 consecutive
upright samples (150 steps); with PILCO's ``dt = 0.1`` it is 31 samples.

**Time to balance** is ``t_i = i * dt`` where ``i`` is the first sample of the
first run that reaches the required length (NaN if the episode never
succeeds).  Balanced from reset onwards gives 0.0.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

_EPS = 1e-9


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def hold_steps(dt: float, hold_s: float) -> int:
    """Number of control intervals that make up a ``hold_s`` window."""
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if hold_s < 0:
        raise ValueError(f"hold_s must be non-negative, got {hold_s}")
    return int(math.ceil(hold_s / dt - _EPS))


def balance_metrics(
    alphas: Sequence[float],
    dt: float,
    threshold_deg: float = 10.0,
    hold_s: float = 3.0,
) -> tuple[bool, float]:
    """Success flag and time to balance for one episode.

    Args:
        alphas: per-step pendulum angles (0 = upright) INCLUDING the reset
            observation, so ``alphas[k]`` is at time ``k * dt``. Values are
            wrapped to [-pi, pi) defensively.
        dt: control period of the episode [s].
        threshold_deg: half-width of the upright band [deg] (inclusive).
        hold_s: required duration of the sustained window [s].

    Returns:
        ``(success, time_to_balance)``; ``time_to_balance`` is NaN when the
        episode is not a success. See the module docstring for the exact
        window-counting convention.
    """
    a = wrap_angle(alphas).ravel()
    if a.size == 0:
        return False, float("nan")
    need = hold_steps(dt, hold_s) + 1  # samples in the run
    thr = math.radians(threshold_deg)
    with np.errstate(invalid="ignore"):
        upright = np.abs(a) <= thr + _EPS  # NaN -> False
    run = 0
    for k, ok in enumerate(upright):
        run = run + 1 if ok else 0
        if run >= need:
            start = k - need + 1
            return True, float(start * dt)
    return False, float("nan")


def interaction_to_threshold(
    x: Sequence[float],
    success_rates: Sequence[float],
    threshold: float = 0.9,
) -> float:
    """First x (env steps or seconds of interaction) where success rate >= threshold.

    ``x`` must be sorted ascending and aligned with ``success_rates`` (one
    entry per evaluation checkpoint). NaN success rates are skipped. Returns
    NaN if the threshold is never reached.
    """
    x = np.asarray(x, dtype=float).ravel()
    r = np.asarray(success_rates, dtype=float).ravel()
    if x.shape != r.shape:
        raise ValueError(f"x and success_rates differ in length: {x.size} vs {r.size}")
    if x.size > 1 and np.any(np.diff(x) < 0):
        raise ValueError("x must be sorted ascending")
    with np.errstate(invalid="ignore"):
        hit = np.flatnonzero(r >= threshold - _EPS)
    return float(x[hit[0]]) if hit.size else float("nan")


def mean_std(values: Sequence[float], ddof: int = 0) -> tuple[float, float, int]:
    """``(mean, std, n)`` over the finite entries of ``values`` (NaN/inf ignored).

    ``n`` is the number of finite values used. Returns ``(nan, nan, 0)`` if
    none. ``ddof=0`` (population std, numpy default) unless overridden; with
    ``ddof=1`` and a single value the std is NaN.
    """
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = float(v.mean())
    std = float(v.std(ddof=ddof)) if n - ddof > 0 else float("nan")
    return mean, std, n


def aggregate_curves(
    xs: Sequence[Sequence[float]],
    ys: Sequence[Sequence[float]],
    x_grid: Sequence[float] | None = None,
    n_points: int = 100,
    ddof: int = 0,
) -> dict[str, np.ndarray]:
    """Aggregate multi-seed learning curves onto a common x grid.

    Each seed's curve ``(xs[i], ys[i])`` is linearly interpolated onto the
    grid; grid points outside a seed's x range are NaN for that seed (no
    extrapolation). The default grid spans the overlap of all seeds,
    ``[max_i min(xs[i]), min_i max(xs[i])]``, with ``n_points`` points.

    Returns a dict with ``x``, ``mean``, ``std`` and ``n`` (number of seeds
    contributing at each grid point) plus ``ys`` (seeds x grid matrix).
    """
    if len(xs) != len(ys) or len(xs) == 0:
        raise ValueError("xs and ys must be non-empty and the same length")
    curves = []
    for xi, yi in zip(xs, ys):
        xi = np.asarray(xi, dtype=float).ravel()
        yi = np.asarray(yi, dtype=float).ravel()
        if xi.shape != yi.shape or xi.size == 0:
            raise ValueError("each curve needs matching, non-empty x and y")
        order = np.argsort(xi, kind="stable")
        curves.append((xi[order], yi[order]))
    if x_grid is None:
        lo = max(c[0][0] for c in curves)
        hi = min(c[0][-1] for c in curves)
        if lo > hi:
            raise ValueError("curves have no overlapping x range; pass x_grid")
        grid = np.linspace(lo, hi, n_points)
    else:
        grid = np.asarray(x_grid, dtype=float).ravel()
    mat = np.full((len(curves), grid.size), np.nan)
    for i, (xi, yi) in enumerate(curves):
        inside = (grid >= xi[0] - _EPS) & (grid <= xi[-1] + _EPS)
        mat[i, inside] = np.interp(grid[inside], xi, yi)
    n = np.sum(np.isfinite(mat), axis=0)
    mean = np.full(grid.size, np.nan)
    std = np.full(grid.size, np.nan)
    for j in range(grid.size):
        mean[j], std[j], _ = mean_std(mat[:, j], ddof=ddof)
    return {"x": grid, "mean": mean, "std": std, "n": n, "ys": mat}
