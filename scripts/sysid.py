"""Pendulum system identification from a free-swing recording (arm locked).

With the arm held still (theta_dot = u = 0) the FurutaSim pendulum equation is

    J_p alpha_ddot = m g l sin(alpha) - b_p alpha_dot - c_p sign(alpha_dot)

so a free swing only identifies the ratios  omega_n^2 = m g l / J_p,
beta = b_p / J_p  and  gamma = c_p / J_p.  This script fits (omega_n, beta,
gamma, initial angle, initial rate) by simulating FurutaSim with the arm fixed
and matching the decaying swing with scipy.optimize.least_squares, then turns
the ratios into physical parameters using the measured mass and lengths:

    J_p (implied) = m g l_p / omega_n^2     vs    J_p (model) = J_p_com + m l_p^2

and reports the l_p / J_p consistency (and the l_p that would explain omega_n).

Usage:
    # fit a recording (CSV columns: t [s], alpha [rad, firmware convention: hanging = pi], optional theta)
    uv run python scripts/sysid.py fit swing.csv --m-p 0.052 --L-p 0.30
    uv run python scripts/sysid.py fit swing.csv --m-p 0.052 --L-p 0.30 --l-p 0.16 --J-p-com 4.1e-4

    # record a free swing from the real pendulum (arm locked by the energised stepper):
    # lift the pendulum to ~60-90 deg, start the script, release it.
    uv run python scripts/sysid.py record swing.csv --port /dev/ttyUSB0 --duration 30
    uv run python scripts/sysid.py record swing.csv --sim          # dry run on SimTransport

    # check sign conventions on the hardware (short +/- arm move, pendulum hanging)
    uv run python scripts/sysid.py sign-check --port /dev/ttyUSB0

    # self-test: synthetic swing from FurutaSim with known parameters
    uv run python scripts/sysid.py synthetic
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from furuta.sim.dynamics import FurutaSim, wrap_angle  # noqa: E402
from furuta.sim.params import FurutaParams, load_params  # noqa: E402

G = 9.81


# --------------------------------------------------------------------------- data
def load_csv(path: str | Path) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "t" not in rows[0] or "alpha" not in rows[0]:
        raise ValueError(f"{path}: need CSV columns 't' and 'alpha' (optional 'theta')")
    out = {"t": np.array([float(r["t"]) for r in rows]),
           "alpha": np.array([float(r["alpha"]) for r in rows])}
    if "theta" in rows[0] and rows[0]["theta"] not in ("", None):
        out["theta"] = np.array([float(r["theta"]) for r in rows])
    return out


def save_csv(path: str | Path, t, alpha, theta=None) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "alpha"] + (["theta"] if theta is not None else []))
        for i in range(len(t)):
            w.writerow([f"{t[i]:.6f}", f"{alpha[i]:.6f}"] + ([f"{theta[i]:.6f}"] if theta is not None else []))


def deviation(alpha) -> np.ndarray:
    """Unwrapped angle from hanging: delta = alpha - pi (continuous)."""
    d = np.unwrap(np.asarray(alpha, dtype=float) - math.pi)
    return d - 2 * math.pi * round(float(np.median(d)) / (2 * math.pi))  # centre the swing on 0


def prepare(t, alpha, t_start=None, t_end=None, dt=None):
    """Trim (default: start at the largest |delta| = release) and resample to a uniform grid."""
    t = np.asarray(t, dtype=float)
    d = deviation(alpha)
    if t_start is None:
        t_start = float(t[int(np.argmax(np.abs(d)))])
    t_end = float(t[-1]) if t_end is None else float(t_end)
    if dt is None:
        dt = float(np.median(np.diff(t)))
    dt = max(round(dt, 6), 1e-4)
    tu = np.arange(t_start, t_end + 1e-9, dt)
    return tu - tu[0], np.interp(tu, t, d), dt


# --------------------------------------------------------------------------- model
def simulate_free_swing(omega_n, beta, gamma, delta0, ddelta0, n, dt, dt_sim_max=0.005):
    """FurutaSim with the arm fixed; returns delta = alpha - pi at n samples spaced dt.

    Normalised pendulum (m = l = 1, J = g / omega_n^2) so only the identifiable
    ratios enter: b_p = beta J, c_p = gamma J.
    """
    k = max(1, math.ceil(dt / dt_sim_max - 1e-9))
    J = G / omega_n**2
    p = FurutaParams(g=G, m_p=1.0, l_p=1.0, J_p_com=J - 1.0, b_p=beta * J, c_p=gamma * J,
                     dt=dt, dt_sim=dt / k, a_max=1.0, omega_max=1.0)
    sim = FurutaSim(p)
    sim.reset([0.0, math.pi + delta0, 0.0, ddelta0])
    out = np.empty(n)
    out[0] = delta0
    for i in range(1, n):
        out[i] = sim.step(0.0)[1] - math.pi
    return out


def initial_guess(t, d, dt):
    """omega from the zero-crossing period, beta from the log decrement of the peaks."""
    zc = np.where(np.diff(np.signbit(d)))[0]
    if len(zc) >= 3:
        half = np.mean(np.diff(t[zc]))
        omega = math.pi / half
    else:
        omega = 2 * math.pi
    peaks = [i for i in range(1, len(d) - 1) if abs(d[i]) >= abs(d[i - 1]) and abs(d[i]) > abs(d[i + 1])]
    beta = 0.05
    if len(peaks) >= 3:
        a = np.abs(d[peaks])
        tp = t[peaks]
        ok = a > 1e-3
        if ok.sum() >= 3:
            slope = np.polyfit(tp[ok], np.log(a[ok]), 1)[0]
            beta = max(-2.0 * slope, 1e-4)
    ddelta0 = (d[1] - d[0]) / dt if len(d) > 1 else 0.0
    return np.array([omega, beta, 0.01 * omega**2 * 0.01, d[0], ddelta0])


@dataclass
class FitResult:
    omega_n: float
    beta: float  # b_p / J_p [1/s]
    gamma: float  # c_p / J_p [1/s^2]
    delta0: float
    ddelta0: float
    rms: float  # residual RMS [rad]
    n: int

    @property
    def freq_hz(self) -> float:
        return self.omega_n / (2 * math.pi)


def fit_free_swing(t, alpha, t_start=None, t_end=None, dt=None, dt_sim_max=0.005,
                   verbose: int = 0) -> FitResult:
    tu, d, dt = prepare(t, alpha, t_start, t_end, dt)
    x0 = initial_guess(tu, d, dt)
    n = len(d)

    def resid(x):
        sim = simulate_free_swing(*x, n=n, dt=dt, dt_sim_max=dt_sim_max)
        return wrap_angle(sim - d)

    lb = [0.1, 0.0, 0.0, -math.pi, -100.0]
    ub = [200.0, 50.0, 500.0, math.pi, 100.0]
    x0 = np.clip(x0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    best = None
    # Viscous vs Coulomb can trade off; try a viscous-heavy and a Coulomb-heavy start.
    for g0 in (x0[2], 0.5 * x0[1] * abs(x0[3]) * x0[0]):
        xs = x0.copy()
        xs[2] = max(g0, 1e-6)
        r = least_squares(resid, xs, bounds=(lb, ub), x_scale="jac", verbose=verbose,
                          diff_step=1e-6, xtol=1e-10, ftol=1e-10)
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    rms = float(np.sqrt(np.mean(best.fun**2)))
    return FitResult(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), rms, n)


def physical_report(fit: FitResult, m_p: float, L_p: float, l_p: float | None = None,
                    J_p_com: float | None = None) -> dict[str, float]:
    """Convert ratios to physical parameters and check l_p / J_p consistency."""
    l_p = L_p / 2.0 if l_p is None else l_p
    J_com = m_p * L_p**2 / 12.0 if J_p_com is None else J_p_com
    J_model = J_com + m_p * l_p**2
    J_implied = m_p * G * l_p / fit.omega_n**2
    # l that reproduces omega_n with J_com fixed: m l^2 - (m g / w^2) l + J_com = 0
    a, b, c = m_p, -m_p * G / fit.omega_n**2, J_com
    disc = b * b - 4 * a * c
    l_implied = float("nan")
    if disc >= 0:
        roots = [(-b + s * math.sqrt(disc)) / (2 * a) for s in (1, -1)]
        l_implied = min(roots, key=lambda r: abs(r - l_p))
    return {
        "omega_n": fit.omega_n,
        "freq_hz": fit.freq_hz,
        "beta": fit.beta,
        "gamma": fit.gamma,
        "l_p": l_p,
        "J_p_com": J_com,
        "J_p_model": J_model,
        "J_p_implied": J_implied,
        "J_rel_error": J_model / J_implied - 1.0,
        "l_p_implied": l_implied,
        "equiv_length": G / fit.omega_n**2,  # simple-pendulum length with the same period
        "b_p": fit.beta * J_implied,
        "c_p": fit.gamma * J_implied,
        "b_p_modelJ": fit.beta * J_model,
        "c_p_modelJ": fit.gamma * J_model,
        "suggest_J_p_com": J_implied - m_p * l_p**2,
    }


def format_report(fit: FitResult, rep: dict[str, float] | None) -> str:
    lines = [
        f"fit: {fit.n} samples, residual RMS {math.degrees(fit.rms):.3f} deg",
        f"  omega_n = {fit.omega_n:.4f} rad/s  (f = {fit.freq_hz:.4f} Hz, period {1 / fit.freq_hz:.4f} s)",
        f"  b_p/J_p = {fit.beta:.5g} 1/s     c_p/J_p = {fit.gamma:.5g} 1/s^2",
        f"  initial: delta0 = {math.degrees(fit.delta0):.2f} deg, rate {fit.ddelta0:.3f} rad/s",
    ]
    if rep:
        lines += [
            "physical (with measured mass/length):",
            f"  J_p model   = J_com + m l^2 = {rep['J_p_model']:.4e} kg m^2  (l_p = {rep['l_p']:.4f} m)",
            f"  J_p implied = m g l / w^2   = {rep['J_p_implied']:.4e} kg m^2  "
            f"-> model is {100 * rep['J_rel_error']:+.1f} % off",
            f"  l_p that explains omega_n (J_com fixed): {rep['l_p_implied']:.4f} m;  "
            f"equivalent simple-pendulum length {rep['equiv_length']:.4f} m",
            f"  b_p = {rep['b_p']:.4e} N m s/rad   c_p = {rep['c_p']:.4e} N m   (using J_p implied)",
            "suggested FurutaParams (keeps measured m_p, l_p; matches omega_n exactly):",
            f"  m_p={rep.get('m_p', float('nan')):.4g}, l_p={rep['l_p']:.4g}, "
            f"J_p_com={rep['suggest_J_p_com']:.4e}, b_p={rep['b_p']:.4e}, c_p={rep['c_p']:.4e}",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- synthetic data
def generate_free_swing(params: FurutaParams, delta0: float = 1.0, duration: float = 12.0,
                        rate: float = 50.0, cpr: int | None = 2400, noise_std: float = 0.0,
                        seed: int = 0):
    """Free swing of FurutaSim (arm fixed) sampled at `rate`; returns (t, alpha) in firmware convention."""
    from dataclasses import replace

    dt = 1.0 / rate
    k = max(1, math.ceil(dt / 0.001 - 1e-9))
    p = replace(params, dt=dt, dt_sim=dt / k, delay=0.0)
    sim = FurutaSim(p)
    sim.reset([0.0, math.pi + delta0, 0.0, 0.0])
    n = int(round(duration * rate)) + 1
    d = np.empty(n)
    d[0] = delta0
    for i in range(1, n):
        d[i] = sim.step(0.0)[1] - math.pi
    rng = np.random.default_rng(seed)
    if noise_std:
        d = d + rng.normal(0.0, noise_std, size=n)
    if cpr:
        res = 2 * math.pi / cpr
        d = np.round(d / res) * res
    return np.arange(n) * dt, wrap_angle(d + math.pi)


# --------------------------------------------------------------------------- hardware modes
def _make_env(args):
    from furuta.hardware import HardwareFurutaEnv, SerialTransport, SimTransport

    params = load_params(args.params)
    if args.sim:
        tr = SimTransport(params)
        return HardwareFurutaEnv(tr, params=params), tr
    if not args.port:
        raise SystemExit("--port is required (or use --sim)")
    env = HardwareFurutaEnv(SerialTransport(args.port, args.baud), params=params)
    env.connect()
    return env, None


def record(args) -> Path:
    """Log a free swing: arm armed and held still (driver energised), ping at --rate."""
    from furuta.hardware import protocol as P

    env, sim_tr = _make_env(args)
    st = env.request(P.CMD_RESET, 0)  # arm: driver on, holding torque, theta := 0
    if st.has(P.FLAG_ESTOP):
        raise SystemExit("E-stop latched (button?) - clear it first")
    if sim_tr is not None:  # emulate the user lifting the pendulum and letting go
        sim_tr.sim.reset([0.0, math.pi + math.radians(args.sim_release_deg), 0.0, 0.0])
    else:
        print("recording: release the pendulum now (arm stays locked) ...")
    period = 1.0 / args.rate
    t, alpha, theta = [], [], []
    t_us0, acc = None, 0.0
    tick = env.clock.now()
    n = int(round(args.duration * args.rate))
    for _ in range(n):
        st = env.request(P.CMD_PING)
        if t_us0 is not None:
            acc += ((st.t_us - t_us0) & 0xFFFFFFFF) * 1e-6
        t_us0 = st.t_us
        t.append(acc)
        alpha.append(st.alpha)
        theta.append(st.theta)
        tick += period
        env.clock.sleep_until(tick)
    env.close()
    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_csv(out, np.array(t), np.array(alpha), np.array(theta))
    print(f"wrote {len(t)} samples to {out}; max |theta| = {np.max(np.abs(theta)):.4f} rad "
          f"(should be ~0: arm locked)")
    return out


def sign_check(args) -> dict[str, float]:
    """Short +accel / -accel arm move with the pendulum hanging; checks both sign conventions.

    Expected (README conventions): theta increases, and the hanging pendulum first
    swings toward POSITIVE delta = alpha - pi (positive arm acceleration makes an
    upright pendulum fall toward negative alpha, i.e. a hanging one toward +delta).
    """
    from furuta.hardware import protocol as P

    env, _ = _make_env(args)
    env.request(P.CMD_RESET, 0)
    dt = env.params.dt
    a = args.accel
    prof = [0.0] * 10 + [a] * 5 + [-a] * 5 + [0.0] * 15
    tick = env.clock.now()
    deltas, thetas = [], []
    for u in prof:
        env.request(P.CMD_ACCEL, u)
        tick += dt
        env.clock.sleep_until(tick)
        st = env.request(P.CMD_PING)
        deltas.append(float(wrap_angle(st.alpha - math.pi)))
        thetas.append(st.theta)
    env.request(P.CMD_STOP)
    env.close()
    d = np.array(deltas[10:]) - np.mean(deltas[:10])  # relative to the resting offset
    first = d[np.argmax(np.abs(d) > max(0.2 * np.max(np.abs(d)), 1e-4))] if np.any(d) else 0.0
    res = {"theta_end": thetas[-1], "first_delta": float(first)}
    ok_theta = res["theta_end"] > 0
    ok_alpha = first > 0
    print(f"arm moved to theta = {res['theta_end']:+.4f} rad -> "
          f"{'OK' if ok_theta else 'WRONG: theta is the step count, so this means a firmware bug'}")
    print(f"pendulum first swung to delta = {math.degrees(first):+.2f} deg -> "
          f"{'OK' if ok_alpha else 'WRONG: flip ENC_SIGN in Hardware/FurutaRL/FurutaRL.ino and re-flash'}")
    res["ok"] = bool(ok_theta and ok_alpha)
    return res


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def phys(p):
        p.add_argument("--m-p", type=float, default=None, help="measured pendulum mass [kg]")
        p.add_argument("--L-p", type=float, default=None, help="measured pendulum length [m]")
        p.add_argument("--l-p", type=float, default=None, help="pivot->COM [m] (default L_p/2)")
        p.add_argument("--J-p-com", type=float, default=None,
                       help="inertia about COM [kg m^2] (default uniform rod m L^2/12)")

    f = sub.add_parser("fit", help="fit a free-swing CSV")
    f.add_argument("csv")
    f.add_argument("--t-start", type=float, default=None, help="default: release (largest |delta|)")
    f.add_argument("--t-end", type=float, default=None)
    f.add_argument("--dt", type=float, default=None, help="resampling period (default: median)")
    f.add_argument("--dt-sim", type=float, default=0.005, help="max RK4 step for the fit [s]")
    f.add_argument("--write-params", type=Path, default=None,
                   help="write a FurutaParams JSON matching the fit (e.g. configs/hardware_measured.json)")
    f.add_argument("--base", type=Path, default=ROOT / "configs" / "hardware.json",
                   help="params the rest comes from (arm radius, limits, pendulum mass)")
    phys(f)

    def hw(p):
        p.add_argument("--port", default=None)
        p.add_argument("--baud", type=int, default=921600)
        p.add_argument("--sim", action="store_true", help="use SimTransport instead of hardware")
        p.add_argument("--params", type=Path, default=ROOT / "configs" / "hardware.json",
                       help="model JSON (also the simulated pendulum for --sim)")

    r = sub.add_parser("record", help="record a free swing from the MCU")
    r.add_argument("csv")
    r.add_argument("--duration", type=float, default=30.0)
    r.add_argument("--rate", type=float, default=100.0, help="sampling rate [Hz]")
    r.add_argument("--sim-release-deg", type=float, default=60.0)
    hw(r)

    s = sub.add_parser("sign-check", help="verify DIR/encoder sign conventions")
    s.add_argument("--accel", type=float, default=10.0, help="[rad/s^2]")
    hw(s)

    y = sub.add_parser("synthetic", help="self-test on FurutaSim data with known parameters")
    y.add_argument("--b-p", type=float, default=2e-4)
    y.add_argument("--c-p", type=float, default=2e-4)
    y.add_argument("--duration", type=float, default=12.0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "record":
        return record(args)
    if args.cmd == "sign-check":
        return sign_check(args)
    if args.cmd == "synthetic":
        true = FurutaParams.uniform_rod(0.05, 0.30, b_p=args.b_p, c_p=args.c_p)
        t, alpha = generate_free_swing(true, duration=args.duration)
        fit = fit_free_swing(t, alpha)
        rep = physical_report(fit, true.m_p, true.L_p)
        rep["m_p"] = true.m_p
        print(format_report(fit, rep))
        print(f"truth: omega_n = {true.natural_freq:.4f}, b_p = {true.b_p:.4e}, c_p = {true.c_p:.4e}")
        return fit, rep
    data = load_csv(args.csv)
    if "theta" in data and np.max(np.abs(data["theta"] - data["theta"][0])) > 0.01:
        print("warning: the arm moved during the recording (|delta theta| > 0.01 rad); "
              "the fit assumes it is locked")
    fit = fit_free_swing(data["t"], data["alpha"], args.t_start, args.t_end, args.dt, args.dt_sim)
    rep = None
    if args.m_p is not None and args.L_p is not None:
        rep = physical_report(fit, args.m_p, args.L_p, args.l_p, args.J_p_com)
        rep["m_p"] = args.m_p
    print(format_report(fit, rep))
    if args.write_params:
        out = write_fitted_params(fit, load_params(args.base), args.write_params, source=args.csv)
        print(f"wrote {out}  (a = m g l / J = {fit.omega_n**2:.1f} 1/s^2; compare with the firmware's 'c' output)")
    return fit, rep


def write_fitted_params(fit: FitResult, base: FurutaParams, path, source: str = "") -> Path:
    """Equivalent uniform rod with the base's mass that reproduces the fitted swing exactly.

    The free-swing dynamics depend only on omega_n^2 = m g l / J, b_p / J and c_p / J, and
    the arm coupling m l r / J = r omega_n^2 / g, so any rigid pendulum with these three
    ratios behaves identically in the simulator. A uniform rod of length L has
    omega_n^2 = 1.5 g / L.
    """
    import json

    L = 1.5 * G / fit.omega_n**2
    rod = FurutaParams.uniform_rod(base.m_p, L)
    data = base.to_dict()
    data.update(m_p=rod.m_p, L_p=rod.L_p, l_p=rod.l_p, J_p_com=rod.J_p_com,
                b_p=fit.beta * rod.J_p, c_p=fit.gamma * rod.J_p)
    data = {"_about": f"fitted by scripts/sysid.py from {source}: omega_n = {fit.omega_n:.4f} rad/s, "
                      f"b_p/J = {fit.beta:.4g}, c_p/J = {fit.gamma:.4g}, residual {math.degrees(fit.rms):.2f} deg. "
                      "The pendulum is an equivalent uniform rod with the same dynamics.", **data}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


if __name__ == "__main__":
    main()
