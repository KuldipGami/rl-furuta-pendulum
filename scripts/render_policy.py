"""Render swing-up animations (GIF) of the Furuta controllers.

Each frame shows a perspective 3D view of the arm + pendulum (with ground
shadows), time-series strips of alpha / theta / action with a moving cursor,
and a title with method, time and episode success. The view background and
the strips are shaded green while |alpha| < 10 deg (the success band).

    uv run python scripts/render_policy.py --method sac_dr --seed 3 --episode-seed 0 \\
        --out results/videos/sac_dr.gif
    uv run python scripts/render_policy.py --method lqr --params-scale length=1.3 \\
        --out results/videos/lqr_len13.gif
    uv run python scripts/render_policy.py --all          # one GIF per method + comparison

Methods: lqr | sac | sac_dr | sac_dr_vp01 | pilco_stabilize | pilco_swingup.
Controllers are loaded with scripts/robustness_eval.py's loaders. The episode
is a standard 10 s / 50 Hz evaluation episode (furuta.eval.evaluate with
record=True), shown in real time at 25 fps (every 2nd sample).

``--all`` picks, per method, the training seed with the best nominal success
(results/robustness/rows.csv for SAC, progress.csv for PILCO; ties broken by
mean success over all robustness configs), renders it on nominal params, and
renders a side-by-side LQR vs SAC vs SAC+DR comparison at pendulum length x1.3.

GIFs are written with Pillow directly (shared palette -> small delta frames);
an ``--out *.mp4`` is piped to ffmpeg if it is on PATH.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)

from furuta.envs import FurutaEnv  # noqa: E402
from furuta.eval import evaluate  # noqa: E402
from furuta.sim.params import FurutaParams  # noqa: E402


def _load_robustness_module():
    spec = importlib.util.spec_from_file_location("robustness_eval", ROOT / "scripts" / "robustness_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RB = _load_robustness_module()

METHODS = ("lqr", "sac", "sac_dr", "sac_dr_vp01", "pilco_stabilize", "pilco_swingup")
LABELS = {**RB.LABELS, "pilco_stabilize": "PILCO (stabilize)", "pilco_swingup": "PILCO (swing-up)"}
COLORS = {**RB.COLORS, "lqr": "#8c564b",  # lqr is near-black in plots; brown keeps it distinct from the arm
          "pilco_stabilize": "#9467bd", "pilco_swingup": "#d62728"}
# PILCO tasks use their own initial state / noise (see scripts/train_pilco.py TASKS).
PILCO_TASKS = {"pilco_stabilize": ("stabilize", (0.0, 0.0, 0.0, 0.0), 0.1),
               "pilco_swingup": ("swingup", (0.0, math.pi, 0.0, 0.0), 0.05)}
SCALE_KEYS = {"mass": "mass_scale", "length": "length_scale", "friction": "friction_scale", "delay": "delay"}

FPS = 25
THR_DEG = 10.0
BAND = "#2ca02c"


# --------------------------------------------------------------------------- controllers / rollout
def checkpoint_path(method: str, seed: int, results_root: Path) -> Path | None:
    if method == "lqr":
        return None
    if method in RB.SAC_TAGS:
        return results_root / "sac" / RB.SAC_TAGS[method] / f"seed{seed}" / "best.pt"
    if method in PILCO_TASKS:
        return results_root / "pilco" / PILCO_TASKS[method][0] / f"seed{seed}" / "policy.pt"
    raise ValueError(f"unknown method {method!r}")


def load_controller(method: str, seed: int, results_root: Path):
    path = checkpoint_path(method, seed, results_root)
    if path is not None and not path.is_file():
        raise FileNotFoundError(path)
    if method in PILCO_TASKS:
        return RB.load_pilco(path)
    return RB.load_policy(method, None if path is None else str(path), FurutaParams())


def make_env(method: str, params: FurutaParams) -> FurutaEnv:
    if method in PILCO_TASKS:
        _, init_state, noise = PILCO_TASKS[method]
        return FurutaEnv(params, init_noise=noise, init_state=init_state)
    return RB.make_env(params)


def rollout(method: str, seed: int, episode_seed: int, params: FurutaParams, results_root: Path) -> dict:
    policy = load_controller(method, seed, results_root)
    env = make_env(method, params)
    res = evaluate(policy, env, n_episodes=1, seed=episode_seed, record=True)
    tr = res.trajectories[0]
    tr.update(success=bool(res.success[0]), ttb=float(res.time_to_balance[0]),
              terminated=bool(res.terminated[0]), params=params, method=method, seed=seed,
              episode_seed=episode_seed)
    return tr


def parse_scales(items) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in SCALE_KEYS or not v:
            raise SystemExit(f"--params-scale expects key=value with key in {list(SCALE_KEYS)}, got {it!r}")
        out[SCALE_KEYS[k]] = float(v)
    return out


def scale_text(scales: dict) -> str:
    parts = []
    for k, v in scales.items():
        if k == "delay":
            parts.append(f"delay {v * 1000:.0f} ms")
        elif not math.isclose(v, 1.0):
            parts.append(f"{k.replace('_scale', '')} x{v:g}")
    return ", ".join(parts) if parts else "nominal params"


# --------------------------------------------------------------------------- 3D projection
class Camera:
    """Pinhole camera looking at ``target`` from azimuth/elevation (z up)."""

    def __init__(self, az_deg=-60.0, el_deg=18.0, dist=1.25, target=(0.0, 0.0, -0.03), focal=1.0):
        az, el = math.radians(az_deg), math.radians(el_deg)
        self.target = np.asarray(target, float)
        self.pos = self.target + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                                  math.sin(el)])
        f = self.target - self.pos
        self.fwd = f / np.linalg.norm(f)
        r = np.cross(self.fwd, [0.0, 0.0, 1.0])
        self.right = r / np.linalg.norm(r)
        self.up = np.cross(self.right, self.fwd)
        self.focal = focal

    def project(self, pts):
        """(N,3) world -> (u, v, depth) arrays."""
        d = np.atleast_2d(pts) - self.pos
        z = d @ self.fwd
        return self.focal * (d @ self.right) / z, self.focal * (d @ self.up) / z, z


GROUND_Z = -0.44  # below the longest hanging pendulum (0.39 m at length x1.3)
GROUND_HALF = 0.32


def geometry(theta: float, alpha: float, p: FurutaParams):
    """Arm tip E and pendulum tip P in world coords (alpha = 0 upright).

    Same convention as FurutaEnv.render: the pendulum swings in the plane
    perpendicular to the arm, horizontal offset -L sin(alpha) along the arm
    tangent, height L cos(alpha) above the joint.
    """
    e = np.array([p.r_arm * math.cos(theta), p.r_arm * math.sin(theta), 0.0])
    t = np.array([-math.sin(theta), math.cos(theta), 0.0])
    tip = e + p.L_p * (-math.sin(alpha) * t + np.array([0.0, 0.0, math.cos(alpha)]))
    return e, tip


def wrap_deg(a):
    return (np.degrees(a) + 180.0) % 360.0 - 180.0


def _with_breaks(t, y, jump=180.0):
    """Insert NaNs where a wrapped angle jumps so lines don't streak across the plot."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    idx = np.where(np.abs(np.diff(y)) > jump)[0] + 1
    return np.insert(t, idx, np.nan), np.insert(y, idx, np.nan)


# --------------------------------------------------------------------------- one controller panel
class Panel:
    """3D view + time-series strips for one trajectory; ``update(k)`` draws sample k."""

    STRIPS = {
        "alpha": ("alpha [deg]", (-190, 190)),
        "theta": ("theta [deg]", (-190, 190)),
        "action": ("action", (-1.15, 1.15)),
    }

    def __init__(self, view_ax, strip_axes: dict, tr: dict, cam: Camera, title_prefix: str = "",
                 compact: bool = False):
        self.ax, self.tr, self.cam = view_ax, tr, cam
        self.p: FurutaParams = tr["params"]
        self.color = COLORS[tr["method"]]
        self.alphas, self.thetas = np.asarray(tr["alphas"]), np.asarray(tr["thetas"])
        self.t = np.asarray(tr["t"])
        self.T = len(self.t)
        self.inband = np.abs(wrap_deg(self.alphas)) < THR_DEG
        self.title_prefix = title_prefix
        self.compact = compact
        self._setup_view()
        self._setup_strips(strip_axes)

    # -- static scene ---------------------------------------------------------
    def _line(self, pts, **kw):
        u, v, _ = self.cam.project(np.asarray(pts, float))
        return self.ax.plot(u, v, **kw)[0]

    def _setup_view(self):
        ax, p = self.ax, self.p
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # fixed limits: cover the largest pendulum used in the robustness study (L x1.3)
        # fixed limits: every reachable pendulum-tip position for the largest
        # pendulum in the robustness study (L x1.3), plus the ground square
        L = max(p.L_p, 1.3 * FurutaParams().L_p)
        g = GROUND_HALF
        th, al = np.meshgrid(np.linspace(-np.pi, np.pi, 37), np.linspace(-np.pi, np.pi, 37))
        tips = [geometry(a, b, replace(p, L_p=L))[1] for a, b in zip(th.ravel(), al.ravel())]
        ground = [[x, y, GROUND_Z] for x in (-g, g) for y in (-g, g)]
        u, v, _ = self.cam.project(np.array(tips + ground))
        pad = 0.02
        ax.set_xlim(u.min() - pad, u.max() + pad)
        ax.set_ylim(v.min() - pad, v.max() + pad)

        # ground grid
        for x in np.linspace(-g, g, 7):
            self._line([[x, -g, GROUND_Z], [x, g, GROUND_Z]], color="0.86", lw=0.7, zorder=0)
            self._line([[-g, x, GROUND_Z], [g, x, GROUND_Z]], color="0.86", lw=0.7, zorder=0)
        # base column + motor axis
        self._line([[0, 0, GROUND_Z], [0, 0, -0.02]], color="0.5", lw=12, solid_capstyle="butt", zorder=2)
        # arm travel circle and the theta limit (+/- pi coincide at the back)
        ang = np.linspace(0, 2 * np.pi, 120)
        circ = np.stack([p.r_arm * np.cos(ang), p.r_arm * np.sin(ang), np.zeros_like(ang)], 1)
        self._line(circ, color="0.65", lw=0.8, ls=(0, (3, 3)), zorder=1)
        lim = p.theta_limit
        self._line([[0.9 * p.r_arm * math.cos(lim), 0.9 * p.r_arm * math.sin(lim), 0],
                    [1.1 * p.r_arm * math.cos(lim), 1.1 * p.r_arm * math.sin(lim), 0]],
                   color="#d62728", lw=2, zorder=1)

        # dynamic artists
        kw = dict(solid_capstyle="round")
        self.sh_arm = ax.plot([], [], color="0.75", lw=4, alpha=0.7, zorder=0.5, **kw)[0]
        self.sh_pend = ax.plot([], [], color="0.75", lw=3, alpha=0.7, zorder=0.5, **kw)[0]
        self.ref = ax.plot([], [], color=BAND, lw=1, ls=(0, (2, 2)), alpha=0.8, zorder=1.5)[0]
        self.arm = ax.plot([], [], color="#222222", lw=6, **kw)[0]
        self.pend = ax.plot([], [], color=self.color, lw=4, **kw)[0]
        self.joint = ax.plot([], [], "o", color="#222222", ms=6)[0]
        self.bob = ax.plot([], [], "o", color=self.color, mec="k", mew=0.8, ms=9)[0]
        self.hub = ax.plot([], [], "o", color="0.3", ms=8, zorder=3)[0]
        fs = 9 if self.compact else 10
        self.title = ax.set_title("", fontsize=fs, loc="left")
        self.badge = ax.text(0.99, 0.02, "", transform=ax.transAxes, ha="right", va="bottom",
                             fontsize=fs - 1, fontweight="bold")
        ax.set_facecolor("white")

    def _setup_strips(self, strip_axes):
        self.cursors = []
        t, a = self.t, self.tr
        acts = np.asarray(a["actions"]).reshape(-1)
        series = {
            "alpha": _with_breaks(t, wrap_deg(self.alphas)),
            "theta": (t, np.degrees(self.thetas)),
            "action": (t[: len(acts)], acts),
        }
        for name, ax in strip_axes.items():
            label, ylim = self.STRIPS[name]
            x, y = series[name]
            if name == "action":
                ax.step(x, y, where="post", color=self.color, lw=0.9)
            else:
                ax.plot(x, y, color=self.color, lw=1.1)
            if name == "alpha":
                ax.axhspan(-THR_DEG, THR_DEG, color=BAND, alpha=0.25, lw=0)
            if name == "theta":
                for s in (-1, 1):
                    ax.axhline(s * math.degrees(self.p.theta_limit), color="#d62728", lw=0.7, ls="--")
            ax.fill_between(t, 0, 1, where=self.inband, transform=ax.get_xaxis_transform(),
                            color=BAND, alpha=0.12, lw=0, step="mid")
            ax.axhline(0, color="0.7", lw=0.5)
            ax.set_xlim(0, t[-1])
            ax.set_ylim(*ylim)
            if name in ("alpha", "theta"):
                ax.set_yticks([-180, 0, 180])
            else:
                ax.set_yticks([-1, 0, 1])
            ax.tick_params(labelsize=7, length=2, pad=1)
            ax.set_ylabel(label, fontsize=7.5, labelpad=1)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            self.cursors.append(ax.axvline(0, color="k", lw=1))
        last = list(strip_axes.values())[-1]
        last.set_xlabel("time [s]", fontsize=7.5, labelpad=1)
        for ax in list(strip_axes.values())[:-1]:
            ax.tick_params(labelbottom=False)

    # -- per frame -------------------------------------------------------------
    def update(self, k: int):
        k = min(k, self.T - 1)
        th, al = float(self.thetas[k]), float(self.alphas[k])
        p, cam = self.p, self.cam
        o = np.zeros(3)
        e, tip = geometry(th, al, p)
        (u, v, d) = cam.project(np.stack([o, e, tip, e + np.array([0, 0, p.L_p])]))
        self.arm.set_data(u[:2], v[:2])
        self.pend.set_data(u[1:3], v[1:3])
        self.joint.set_data([u[1]], [v[1]])
        self.bob.set_data([u[2]], [v[2]])
        self.hub.set_data([u[0]], [v[0]])
        self.ref.set_data([u[1], u[3]], [v[1], v[3]])
        # painter's algorithm: nearer segments on top
        za, zp = 0.5 * (d[0] + d[1]), 0.5 * (d[1] + d[2])
        base = 10.0
        self.arm.set_zorder(base - za)
        self.joint.set_zorder(base - za + 0.01)
        self.pend.set_zorder(base - zp)
        self.bob.set_zorder(base - d[2] + 0.02)
        shadow = np.stack([o, e, tip]) * np.array([1, 1, 0]) + np.array([0, 0, GROUND_Z])
        su, sv, _ = cam.project(shadow)
        self.sh_arm.set_data(su[:2], sv[:2])
        self.sh_pend.set_data(su[1:3], sv[1:3])

        up = bool(self.inband[k])
        self.ax.set_facecolor("#e3f4e1" if up else "white")
        tr = self.tr
        t = self.t[k]
        if tr["success"]:
            res = f"SUCCESS (balanced at {tr['ttb']:.1f} s)"
            col = BAND
        elif tr["terminated"]:
            res, col = "FAIL (arm limit)", "#d62728"
        else:
            res, col = "FAIL", "#d62728"
        if self.compact:
            self.title.set_text(f"{self.title_prefix}\nt = {t:4.1f} s")
        else:
            self.title.set_text(f"{self.title_prefix}   t = {t:4.1f} s")
        self.badge.set_text(res)
        self.badge.set_color(col)
        for c in self.cursors:
            c.set_xdata([t, t])


# --------------------------------------------------------------------------- figures -> GIF
def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _frame_indices(T: int, dt: float) -> list[int]:
    step = max(1, int(round(1.0 / (FPS * dt))))
    idx = list(range(0, T, step))
    return idx + [T - 1] * FPS  # hold the final frame for 1 s


def write_animation(frames: list[np.ndarray], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".mp4":
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg not found; use a .gif output")
        h, w, _ = frames[0].shape
        h2, w2 = h - h % 2, w - w % 2
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w2}x{h2}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p",
               "-vcodec", "libx264", "-crf", "23", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f[:h2, :w2]).tobytes())
        proc.stdin.close()
        proc.wait()
        return
    # GIF: one shared adaptive palette (built from sampled frames) so Pillow can
    # store only the changed region of each frame -> small files.
    sample = frames[:: max(1, len(frames) // 8)]
    montage = Image.fromarray(np.concatenate(sample, axis=0))
    pal = montage.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    imgs = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / FPS), loop=0,
                 optimize=False, disposal=1)


def render_single(tr: dict, out: Path, scales: dict, dpi: int = 80) -> None:
    fig = plt.figure(figsize=(8.0, 4.0), dpi=dpi)
    gs = fig.add_gridspec(3, 2, width_ratios=(1.15, 1.0), left=0.01, right=0.985, top=0.9, bottom=0.11,
                          wspace=0.18, hspace=0.18)
    view = fig.add_subplot(gs[:, 0])
    strips = {n: fig.add_subplot(gs[i, 1]) for i, n in enumerate(("alpha", "theta", "action"))}
    seed_txt = "" if tr["method"] == "lqr" else f" (seed {tr['seed']})"
    panel = Panel(view, strips, tr, Camera(), title_prefix=f"{LABELS[tr['method']]}{seed_txt}")
    fig.suptitle(f"Furuta swing-up, {scale_text(scales)}  |  episode seed {tr['episode_seed']}",
                 fontsize=9, x=0.01, ha="left", color="0.35")
    frames = []
    for k in _frame_indices(panel.T, float(tr["t"][1] - tr["t"][0])):
        panel.update(k)
        frames.append(_fig_to_rgb(fig))
    plt.close(fig)
    write_animation(frames, out)


def render_comparison(trs: list[dict], out: Path, scales: dict, dpi: int = 72) -> None:
    n = len(trs)
    fig = plt.figure(figsize=(3.6 * n, 5.0), dpi=dpi)
    gs = fig.add_gridspec(3, n, height_ratios=(3.2, 1.0, 1.0), left=0.05, right=0.99, top=0.86,
                          bottom=0.08, wspace=0.28, hspace=0.22)
    panels = []
    for j, tr in enumerate(trs):
        view = fig.add_subplot(gs[0, j])
        strips = {"alpha": fig.add_subplot(gs[1, j]), "action": fig.add_subplot(gs[2, j])}
        seed_txt = "" if tr["method"] == "lqr" else f" (seed {tr['seed']})"
        panels.append(Panel(view, strips, tr, Camera(), title_prefix=f"{LABELS[tr['method']]}{seed_txt}",
                            compact=True))
    fig.suptitle(f"Robustness: {scale_text(scales)} (controllers tuned/trained at nominal; DR range +/-30 %)  |  ep. seed "
                 f"{trs[0]['episode_seed']}", fontsize=11)
    T = max(p.T for p in panels)
    frames = []
    for k in _frame_indices(T, float(trs[0]["t"][1] - trs[0]["t"][0])):
        for p in panels:
            p.update(k)
        frames.append(_fig_to_rgb(fig))
    plt.close(fig)
    write_animation(frames, out)


# --------------------------------------------------------------------------- best-seed selection
def best_seed(method: str, results_root: Path) -> int | None:
    """Training seed with the highest nominal eval success (None if no checkpoint)."""
    if method == "lqr":
        return 0
    if method in PILCO_TASKS:
        scores = []
        for d in sorted((results_root / "pilco" / PILCO_TASKS[method][0]).glob("seed*")):
            m = RB.SEED_DIR_RE.match(d.name)
            if not m or not (d / "policy.pt").is_file():
                continue
            sr, ret = 0.0, -math.inf
            prog = d / "progress.csv"
            if prog.is_file():
                with open(prog) as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    sr, ret = float(rows[-1]["success_rate"]), float(rows[-1]["mean_return"])
            scores.append(((sr, ret), int(m.group(1))))
        return max(scores)[1] if scores else None
    found = [s for s, _ in RB.discover_seed_checkpoints(results_root / "sac" / RB.SAC_TAGS[method])]
    if not found:
        return None
    nominal, overall = {}, {}
    rows_csv = results_root / "robustness" / "rows.csv"
    if rows_csv.is_file():
        with open(rows_csv) as f:
            for r in csv.DictReader(f):
                if r["method"] != method or int(r["seed"]) not in found:
                    continue
                s = int(r["seed"])
                overall.setdefault(s, []).append(float(r["success_rate"]))
                if r["sweep"] == "nominal":
                    nominal[s] = float(r["success_rate"])
    return max(found, key=lambda s: (nominal.get(s, -1.0), np.mean(overall.get(s, [-1.0])), -s))


# --------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--seed", type=int, default=None, help="training seed (default: best by eval success)")
    ap.add_argument("--episode-seed", type=int, default=0)
    ap.add_argument("--params-scale", nargs="*", default=[], metavar="KEY=VAL",
                    help="mass=, length=, friction= (scale factors) and/or delay= (seconds)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--all", action="store_true", help="render every available method + comparison GIF")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "videos", help="for --all")
    ap.add_argument("--compare-scale", nargs="*", default=["length=1.3"], metavar="KEY=VAL",
                    help="perturbation for the --all comparison GIF")
    args = ap.parse_args(argv)
    if not args.all and not args.method:
        ap.error("--method is required unless --all is given")
    return args


def _describe(tr, out):
    status = f"success, ttb {tr['ttb']:.2f} s" if tr["success"] else "fail"
    print(f"  {out}  [{status}]  {out.stat().st_size / 1e6:.2f} MB", flush=True)


def main(argv=None):
    args = parse_args(argv)
    root = args.results_root
    if not args.all:
        scales = parse_scales(args.params_scale)
        params = FurutaParams().perturbed(**scales)
        seed = args.seed if args.seed is not None else best_seed(args.method, root)
        if seed is None:
            raise SystemExit(f"no checkpoints for {args.method}")
        tr = rollout(args.method, seed, args.episode_seed, params, root)
        out = args.out or args.out_dir / f"{args.method}_s{seed}_ep{args.episode_seed}.gif"
        render_single(tr, out, scales)
        _describe(tr, out)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for m in METHODS:
        s = best_seed(m, root)
        if s is None:
            print(f"  skip {m}: no checkpoints")
            continue
        seeds[m] = s
        try:
            tr = rollout(m, s, args.episode_seed, FurutaParams(), root)
        except Exception as e:  # e.g. checkpoint being rewritten by a running trainer
            print(f"  skip {m} seed{s}: {type(e).__name__}: {e}")
            continue
        out = args.out_dir / f"{m}_nominal.gif"
        render_single(tr, out, {})
        _describe(tr, out)

    scales = parse_scales(args.compare_scale)
    params = FurutaParams().perturbed(**scales)
    trs = [rollout(m, seeds[m], args.episode_seed, params, root) for m in ("lqr", "sac", "sac_dr") if m in seeds]
    tag = "_".join(f"{k.replace('_scale', '')}{v:g}" for k, v in scales.items()) or "nominal"
    out = args.out_dir / f"compare_{tag}.gif"
    render_comparison(trs, out, scales)
    print(f"  {out}  [" + ", ".join(f"{t['method']}: {'success' if t['success'] else 'fail'}" for t in trs)
          + f"]  {out.stat().st_size / 1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
