# Running RL policies on the real pendulum

The laptop runs the policy at 50 Hz and sends an arm acceleration every 20 ms. The ESP32 keeps
your 1 kHz step generator, encoder, observer and arm-limit stop, and replies with the state.
Firmware: `FurutaRL/FurutaRL.ino`. It is your `InvertedPendulum` sketch plus a binary "PC mode",
and your text commands (`s`, `b`, `c`, `x`, ...) still work.

> Compiles cleanly with esp32 core 3.3.12 (ESP32 Dev Module, all warnings on), but it has not
> run on the board yet.

## Differences from InvertedPendulum.ino

| | InvertedPendulum | FurutaRL |
|---|---|---|
| Baud | 115200 | **921600** (set the Serial Monitor to match) |
| Text commands | single letter | letter **+ Enter** (line ending "Newline" in the Serial Monitor) |
| Driver at boot | enabled | **disabled** until the PC (or `e` / `s` / `b` / `c`) enables it |
| Calibration | measured at every start | `c` still measures, but PC runs use the compiled `ENC_SIGN` and `PEND_A` (opening the port from the PC reboots the ESP32) |

## One-time setup

1. **Flash** `FurutaRL/FurutaRL.ino` (ESP32 Dev Module, same as before).
2. **Calibrate.** Serial Monitor at 921600, line ending "Newline". Let the stick hang still and
   send `c`. Copy the printed `ENC_SIGN` and `PEND_A` into the top of `FurutaRL.ino` and flash
   again.
3. **Check your own controller in this sketch:** `s` (swing-up + balance), `x` to stop. It
   should behave exactly as before.
4. **Close the Serial Monitor** (only one program can use the port). On the laptop, from the
   project folder:
   ```bash
   uv add pyserial
   ls /dev/ttyUSB*        # the ESP32 is usually /dev/ttyUSB0
   ```
5. **Sign check:** a small arm move with the stick hanging. Both lines must say OK.
   ```bash
   uv run python scripts/sysid.py sign-check --port /dev/ttyUSB0
   ```
   If the pendulum line says WRONG, flip `ENC_SIGN` in the sketch and flash again.
6. **Free swing (friction and period):** the arm stays locked. Start the command, lift the stick
   to about 60–90° and let go:
   ```bash
   uv run python scripts/sysid.py record results/hardware/swing.csv --port /dev/ttyUSB0 --duration 20
   uv run python scripts/sysid.py fit results/hardware/swing.csv --write-params configs/hardware_measured.json
   ```
   The fit prints `a = m g l / J`. It should agree with the `c` calibration. Training used an
   estimate of 129 (`configs/hardware.json`). If the measured value is more than about 10 %
   different, the policies get retrained on `configs/hardware_measured.json`.

## Trials (20 each, as in the proposal)

Keep a hand near the 12 V switch. Ctrl-C sends an E-stop: the driver turns off and the arm goes
limp. After an E-stop, turn the arm back to its centre by hand before the next run.

```bash
# your controller, run from the laptop (same logging and success rule as the RL policies)
uv run python scripts/hw_trials.py --method firmware --pend-a <PEND_A> --port /dev/ttyUSB0 --pause

# SAC (penalty only / DR + penalty): pick the best seed from the dashboard
uv run python scripts/hw_trials.py --method sac_vp01    --checkpoint results/sac/hw_vp01/seed0/best.pt    --port /dev/ttyUSB0 --pause
uv run python scripts/hw_trials.py --method sac_dr_vp01 --checkpoint results/sac/hw_dr_vp01/seed0/best.pt --port /dev/ttyUSB0 --pause
```

`--pause` waits for Enter before each trial. Before every trial the laptop centres the arm,
damps the stick until it hangs still, then re-zeros the encoder. Results go to
`results/hardware/<method>_hw_<time>/`: `trials.csv`, `summary.json` and `trajectories.npz`
(the full state and command log of every trial).

Start with a few trials (`--trials 3`) and watch the first one with your hand on the switch.

### Paper protocol (what was run)

20 trials per controller, every trial counted (pilots included, nothing repeated or dropped):
the firmware controller 20 times, each SAC variant four times per seed for all five seeds. The
remaining trials after the pilots are grouped into batches:

```bash
uv run python scripts/hw_batch.py dr         # SAC + DR + penalty
uv run python scripts/hw_batch.py nodr       # SAC + penalty, no DR
uv run python scripts/hw_batch.py firmware   # firmware controller (measured model)
```

`--dry` lists a batch, and `--skip N` resumes it after N items. Then collect everything into
the paper (tables, figures, appendix, macros):

```bash
uv run python scripts/hw_report.py --emulate   # --no-emulate while trials are running
```

## Dry run without hardware

Every command above also runs against a software emulator of the board: replace
`--port /dev/ttyUSB0` with `--sim`.
