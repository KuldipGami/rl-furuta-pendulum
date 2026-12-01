"""Run a batch of hardware trials back to back (one scripts/hw_trials.py run per item).

    uv run python scripts/hw_batch.py dr          # SAC + DR + penalty, remaining seeds
    uv run python scripts/hw_batch.py nodr        # SAC + penalty, remaining seeds
    uv run python scripts/hw_batch.py firmware    # firmware controller
    uv run python scripts/hw_batch.py dr --dry    # list what would run

Every item waits for Enter before each trial (hw_trials --pause). Ctrl-C = E-stop and ends
the batch; rerun the same batch with --skip N to skip the N items already done. Results go to
results/hardware/<method>_hw_<time>/ as usual; scripts/hw_report.py collects them.

The main evaluation is 4 trials on each of the 5 training seeds per SAC method (20 trials,
no seed picked by hand) and 20 trials of the firmware controller. The batches below are what
was left after the 3-trial pilot runs of 2026-11-30.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = "/dev/ttyUSB0"
PEND_A = 118.7  # free-swing fit, also flashed as PEND_A

# batch -> [(label, method, seed or None, trials)]
BATCHES = {
    "dr": [("SAC + DR, seed 0", "sac_dr_vp01", 0, 1)]
          + [(f"SAC + DR, seed {s}", "sac_dr_vp01", s, 4) for s in (1, 2, 3, 4)],
    "nodr": [(f"SAC without DR, seed {s}", "sac_vp01", s, 1) for s in (0, 2, 4)]
            + [(f"SAC without DR, seed {s}", "sac_vp01", s, 4) for s in (1, 3)],
    "firmware": [("Firmware controller", "firmware", None, 17)],
}
TAGS = {"sac_dr_vp01": "hw_dr_vp01", "sac_vp01": "hw_vp01"}


def _hw_trials():
    spec = importlib.util.spec_from_file_location("hw_trials", ROOT / "scripts" / "hw_trials.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hw_trials"] = mod
    spec.loader.exec_module(mod)
    return mod


def argv_for(method: str, seed: int | None, trials: int, port: str) -> list[str]:
    argv = ["--method", method, "--port", port, "--trials", str(trials), "--pause"]
    if method == "firmware":
        argv += ["--params", str(ROOT / "configs" / "hardware_measured.json"), "--pend-a", str(PEND_A)]
    else:
        argv += ["--checkpoint", str(ROOT / "results" / "sac" / TAGS[method] / f"seed{seed}" / "best.pt")]
    return argv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batch", choices=list(BATCHES))
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N items (already done)")
    ap.add_argument("--dry", action="store_true", help="only list the items")
    args = ap.parse_args(argv)
    items = BATCHES[args.batch][args.skip:]
    total = sum(n for *_, n in items)
    print(f"batch '{args.batch}': {len(items)} items, {total} trials")
    for i, (label, method, seed, n) in enumerate(items, args.skip + 1):
        print(f"  {i}. {label}: {n} trial(s)")
    if args.dry:
        return
    hw = _hw_trials()
    done = 0
    for i, (label, method, seed, n) in enumerate(items, args.skip + 1):
        print(f"\n{'=' * 70}\n  item {i}/{len(BATCHES[args.batch])}: {label}  ({n} trial(s); "
              f"{done}/{total} trials of this batch done)\n{'=' * 70}", flush=True)
        hw.main(argv_for(method, seed, n, args.port))
        done += n
    print(f"\nbatch '{args.batch}' finished: {total} trials")


if __name__ == "__main__":
    main()
