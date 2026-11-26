"""Job registry for the dashboard: every process the GUI can start is defined here.

The browser can only start jobs listed in this file (never arbitrary commands).
To add an experiment, add a Job to `registry()`; the dashboard picks it up on reload.

Job fields:
    id        unique, used for logs/state (results/jobs/)
    args      arguments after the project's Python interpreter, relative to the repo root
    kind      "sac" | "pilco" | "robustness" | "generic"  (selects the progress parser)
    out_dir   where the job writes progress.csv / resume.pt
    total     planned SAC steps or PILCO iterations (for % and ETA)
    resumable whether "--resume" continues from out_dir/resume.pt
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Job:
    id: str
    label: str
    args: list[str]
    kind: str
    out_dir: Path
    total: int | None = None
    resumable: bool = False

    @property
    def progress_file(self) -> Path:
        return self.out_dir / "progress.csv"

    @property
    def resume_file(self) -> Path:
        return self.out_dir / "resume.pt"


@dataclass
class Group:
    name: str
    description: str
    jobs: list[Job] = field(default_factory=list)


def _sac(job_id, label, tag, seed, steps, extra=()):
    out = ROOT / "results" / "sac" / tag / f"seed{seed}"
    args = ["scripts/train_sac.py", "--seed", str(seed), "--total-steps", str(steps),
            "--tag", tag, *extra]
    return Job(job_id, label, args, "sac", out, total=steps, resumable=True)


ROB_METHODS = ["lqr", "sac", "sac_vp01", "sac_dr", "sac_dr_vp01", "pilco"]


def registry() -> list[Group]:
    seeds = range(5)
    groups = [
        Group(
            "2×2 ablation: SAC + velocity penalty, no DR",
            "Isolates the penalty's effect from domain randomization (300k steps, like SAC no-DR).",
            [_sac(f"vp_nodr_s{s}", f"seed {s}", "furuta_vp01_nodr", s, 300_000,
                  ["--vel-penalty", "0.01"]) for s in seeds],
        ),
        Group(
            "Robustness (every SAC seed, LQR, PILCO swing-up)",
            "Mass/length/friction ±30 % and 0–20 ms delay: one factor at a time (9 configs) "
            "and all 81 combinations.",
            [Job("robust_oat", "one at a time (9 configs)",
                 ["scripts/robustness_eval.py", "--methods", *ROB_METHODS, "--workers", "8",
                  "--out", "results/robustness"],
                 "robustness", ROOT / "results" / "robustness"),
             Job("robust_full", "full factorial (81 configs)",
                 ["scripts/robustness_eval.py", "--full-factorial", "--methods", *ROB_METHODS,
                  "--workers", "8", "--out", "results/robustness_full"],
                 "robustness", ROOT / "results" / "robustness_full")],
        ),
        Group(
            "Penalty-weight sensitivity (with DR, 1M steps)",
            "Is 0.01 special? Weights 0.005 and 0.02, 5 seeds each.",
            [_sac(f"dr_vp{w.replace('.', '')}_s{s}", f"w={w} seed {s}", f"furuta_dr_vp{w.replace('0.', '')}", s,
                  1_000_000, ["--dr", "--vel-penalty", w]) for w in ("0.005", "0.02") for s in seeds],
        ),
        Group(
            "Equal budget: SAC no DR, 1M steps",
            "Same 1M-step budget as the DR runs, for a fair final-success comparison.",
            [_sac(f"nodr_1m_s{s}", f"seed {s}", "furuta_1m", s, 1_000_000) for s in seeds],
        ),
        Group(
            "PILCO swing-up retry (random restarts)",
            "Up to 30 iterations, ~15 min each; resumable after every iteration.",
            [Job("pilco_swing_s1", "seed 1",
                 ["scripts/train_pilco.py", "--task", "swingup", "--seed", "1", "--iters", "30",
                  "--horizon", "50", "--restarts", "2", "--threads", "8", "--plot", "--stop-at-success", "1.0",
                  "--out", "results/pilco/swingup_r3/seed1"],
                 "pilco", ROOT / "results" / "pilco" / "swingup_r3" / "seed1", total=30, resumable=True)],
        ),
        Group(
            "Hardware model: SAC (configs/hardware.json)",
            "Policies for the real pendulum. Penalty only (300k, quick first test on hardware) and "
            "DR + penalty (1M, mass/length ±30 %, friction ±70 %, delay 0–20 ms).",
            [_sac(f"hw_vp_s{s}", f"vel. pen., seed {s}", "hw_vp01", s, 300_000,
                  ["--params", "configs/hardware.json", "--vel-penalty", "0.01"]) for s in seeds]
            + [_sac(f"hw_dr_vp_s{s}", f"DR + vel. pen., seed {s}", "hw_dr_vp01", s, 1_000_000,
                    ["--params", "configs/hardware.json", "--dr", "--dr-friction", "0.7",
                     "--vel-penalty", "0.01"]) for s in seeds],
        ),
        Group(
            "Demo",
            "A ~1-minute SAC run for trying the controls.",
            [Job("demo_sac", "tiny SAC run (3k steps)",
                 ["scripts/train_sac.py", "--total-steps", "3000", "--start-steps", "500",
                  "--update-after", "500", "--eval-every", "250", "--eval-episodes", "2",
                  "--out", "results/jobs/demo_sac"],
                 "sac", ROOT / "results" / "jobs" / "demo_sac", total=3000, resumable=True)],
        ),
    ]
    ids = [j.id for g in groups for j in g.jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    return groups
