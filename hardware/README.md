# Furuta pendulum hardware

A stepper motor turns the arm, a quadrature encoder reads the pendulum angle, and a
microcontroller talks to the PC over USB serial. The PC runs `HardwareFurutaEnv`, which
keeps the exact `FurutaEnv` contract (observation, action, reward, termination, 50 Hz,
500 steps), so the same policies run in simulation and on the real pendulum.

```
hardware/firmware/furuta_controller/furuta_controller.ino   MCU firmware (Arduino C++)
furuta/hardware/protocol.py        packet format + CRC (Python side, the single source of truth)
furuta/hardware/transport.py       SerialTransport (pyserial), RealClock, VirtualClock
furuta/hardware/sim_transport.py   SimTransport: emulates the MCU (real packets) on top of FurutaSim
furuta/hardware/serial_env.py      HardwareFurutaEnv (gymnasium.Env)
scripts/sysid.py                   free-swing system identification (record / fit / sign-check)
scripts/hw_trials.py               N controller trials on hardware (or --sim) with logs
```

**pyserial is needed for real hardware only:** `uv add pyserial`. Everything else, tests
included, works without it.

> The firmware has **not been compiled** yet (no toolchain on the dev machine). It was
> checked by reading only. Expect to fix small compile errors on the first build.

## Bill of materials

| Part | Suggested | Notes |
|---|---|---|
| MCU | ESP32 DevKit (WROOM-32) | Recommended: fast, 921600 baud. Arduino Mega 2560 or Uno also work (115200 baud). |
| Stepper | NEMA 17, 1.8°/step (200 steps/rev), ≥ 0.4 N·m | Check the torque at 20 rad/s (≈ 190 rpm) with the arm's inertia |
| Driver | TMC2209 (quiet, standalone STEP/DIR) or DRV8825 / A4988 | Microstepping set by jumpers. Must match `MICROSTEPS` (8 by default) |
| Motor PSU | 12–24 V, ≥ 2 A | With a **physical power switch** on the motor supply (this is the real E-stop) |
| Encoder | 600 PPR incremental quadrature (2400 counts/rev after 4x) | Open-collector or push-pull. If it outputs 5 V, level-shift it for the ESP32 |
| E-stop | Mushroom button, **normally closed** contact | Wired between `PIN_ESTOP` and GND |
| Misc | 100 µF capacitor across VMOT, shaft coupler, arm (~15 cm), pendulum rod (~30 cm), bearing for the pendulum joint, clamp for the base | |

Cable: the encoder cable runs from the rotating arm, and there is no slip ring. The ±π
arm limit (firmware: ±3.6 rad) stops it from winding up.

## Wiring

All pins are set in the **CONFIG BLOCK** at the top of the sketch.

| Signal | ESP32 DevKit | Mega 2560 | Uno / Nano | Connects to |
|---|---|---|---|---|
| STEP | GPIO 26 | D8 | D8 | driver STEP |
| DIR | GPIO 27 | D9 | D9 | driver DIR |
| EN (active LOW) | GPIO 25 | D10 | D10 | driver EN (TMC2209: EN, A4988/DRV8825: ENABLE) |
| Encoder A | GPIO 32 | D2 (INT) | D2 (INT) | encoder A (internal pull-up enabled) |
| Encoder B | GPIO 33 | D3 (INT) | D3 (INT) | encoder B |
| E-stop | GPIO 14 | D7 | D7 | NC button to GND (opening the contact trips the E-stop) |
| LED | GPIO 2 | D13 | D13 | slow blink = not armed, fast = E-stop or arm limit, on = armed |
| GND | GND | GND | GND | driver logic GND, encoder GND, button |
| Logic VCC | 3V3 | 5V | 5V | driver VDD, encoder VCC (if it accepts that voltage) |

Driver side: VMOT and GND go to the motor PSU, with the capacitor close to the driver.
The coils (1A/1B/2A/2B) go to the motor. RESET is tied to SLEEP on A4988/DRV8825. Set
MS1–MS3 for 8x microstepping (or change `MICROSTEPS`). The firmware's `static_assert`
rejects settings where `OMEGA_MAX` would need more than `STEP_TICK_HZ/2` steps per second.
For example, 16x microstepping on AVR (20 kHz tick) fails.

**No E-stop button wired?** With `USE_ESTOP_BUTTON 1` and nothing on the pin, the pull-up
reads HIGH and the board stays E-stopped. Wire the button, jumper the pin to GND, or set
`USE_ESTOP_BUTTON 0`.

## Flashing

**Arduino IDE.** Open `hardware/firmware/furuta_controller/furuta_controller.ino`.
- For ESP32, add the board URL
  `https://espressif.github.io/arduino-esp32/package_esp32_index.json` and select
  *ESP32 Dev Module*. Core 2.x and 3.x are both supported (`#if` on the timer API).
- For AVR, select *Arduino Mega or Mega 2560* or *Arduino Uno*.

Then upload.

**arduino-cli:**
```bash
arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index && arduino-cli core install esp32:esp32
arduino-cli compile --fqbn esp32:esp32:esp32 hardware/firmware/furuta_controller
arduino-cli upload  --fqbn esp32:esp32:esp32 -p /dev/ttyUSB0 hardware/firmware/furuta_controller
# AVR: arduino-cli core install arduino:avr ; --fqbn arduino:avr:mega   (or arduino:avr:uno)
```
On Linux, add yourself to `dialout`. For lower USB latency on FTDI bridges, run
`echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer`. CP210x and CH340
bridges are fine at their defaults.

## Firmware behaviour

- **Boot.** The driver is disabled and motion commands are ignored (`FLAG_BOOT`). The
  pendulum **must hang still at power-up**: the encoder count is zeroed there, which means
  alpha = π (alpha = 0 is upright). The first `CMD_RESET` enables the driver and defines
  arm θ = 0 at the current arm position. Put the arm on its centre mark before that.
- **Arm.** `CMD_ACCEL(a)` is clipped to `A_MAX` (50 rad/s²). A 1 kHz loop integrates it
  into ω, with |ω| ≤ `OMEGA_MAX` (20 rad/s). Steps come from a phase accumulator on a
  fixed-rate timer ISR: 40 kHz on ESP32, 20 kHz on AVR (Timer1), and `micros()` polling
  on other boards. θ is the step count (open loop). θ̇ is the commanded step rate.
- **Pendulum.** Both encoder channels interrupt on CHANGE, with 4x table decoding.
  alpha_dot is the finite difference over the last 20 ms (`VEL_WINDOW`), recomputed every
  1 ms. That is a boxcar filter with about 10 ms delay. There is an optional extra
  low-pass, `ALPHA_DOT_LPF`.
- **Arm limit.** Beyond ±`THETA_LIMIT` (3.6 rad), outward motion is braked at
  `FAULT_DECEL` (200 rad/s²; the stepper may skip steps) and `FLAG_ARM_LIMIT` latches.
  While it is latched, |ω| ≤ `RECOVERY_OMEGA` (2 rad/s) and only inward motion is
  allowed, so the PC can drive the arm home. `CMD_RESET` clears the flag. The env
  terminates at |θ| > π first and sends `CMD_STOP`.
- **Watchdog.** If no valid frame arrives for 100 ms, the arm decelerates to rest at
  `A_MAX` (`FLAG_WATCHDOG`). The next `CMD_ACCEL` clears it.
- **E-stop.** `CMD_ESTOP` or the button stops stepping at once, disables the driver (the
  arm free-wheels) and latches `FLAG_ESTOP`. Because the arm can move freely, θ is no
  longer valid: put the arm back on the centre mark, then call `env.clear_estop()` or
  `reset(options={"clear_estop": True})`.

## Serial protocol

Request/reply over binary frames, little-endian: the MCU answers **every** valid frame
with exactly one `MSG_STATE` and never sends anything unprompted. Baud rate is 921600 on
ESP32 and 115200 on AVR (`SERIAL_BAUD`). On AVR, 500000 and 1000000 also work, but
921600 does not.

**Frame:**

| Bytes | Field | Notes |
|---|---|---|
| 0–1 | sync `A5 5A` | |
| 2 | type | see below |
| 3 | seq | chosen by the PC; echoed in the reply |
| 4 | len | payload length; must equal the fixed length for the type |
| 5 … 4+len | payload | |
| last 2 | CRC-16 (LE) | CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over type, seq, len, payload. Check value `"123456789"` → 0x29B1 |

**Messages:**

| Type | Name | Dir | Payload | Effect |
|---|---|---|---|---|
| 0x01 | `CMD_ACCEL` | PC→MCU | `float32 a` [rad/s²] | Set the arm acceleration (clipped to ±A_MAX). Ignored in BOOT or ESTOP. Clears WATCHDOG and STOP |
| 0x02 | `CMD_RESET` | PC→MCU | `uint8 options` (bit0: re-zero the encoder, so the current angle reads alpha = π) | Stop at once, θ := 0, clear BOOT, ESTOP and ARM_LIMIT, enable the driver |
| 0x03 | `CMD_ESTOP` | PC→MCU | none | Stop at once, disable the driver, latch ESTOP |
| 0x04 | `CMD_PING` | PC→MCU | none | Reply with the state |
| 0x05 | `CMD_STOP` | PC→MCU | none | Decelerate to rest at A_MAX and keep position (cleared by `CMD_ACCEL`) |
| 0x81 | `MSG_STATE` | MCU→PC | 21 bytes, see below | Reply to every valid frame |

**`MSG_STATE` payload (frame = 28 bytes):**

| Offset | Type | Field |
|---|---|---|
| 0 | uint32 | `t_us`: MCU `micros()` (wraps every 71 min) |
| 4 | float32 | `theta` [rad]: arm angle from the step count |
| 8 | float32 | `alpha` [rad]: pendulum angle wrapped to [−π, π), 0 = upright |
| 12 | float32 | `theta_dot` [rad/s]: commanded step rate |
| 16 | float32 | `alpha_dot` [rad/s]: 20 ms finite difference |
| 20 | uint8 | `flags` |

**Flags:**

| Bit | Flag | Meaning |
|---|---|---|
| 0x01 | BOOT | Not armed yet (driver off). Cleared by `CMD_RESET` |
| 0x02 | ESTOP | E-stop latched. Cleared by `CMD_RESET` |
| 0x04 | ARM_LIMIT | Arm went past THETA_LIMIT (latched). Cleared by `CMD_RESET` |
| 0x08 | WATCHDOG | No command for 100 ms, so the arm stops. Cleared by `CMD_ACCEL` |
| 0x10 | STOP | `CMD_STOP` active |
| 0x20 | OMEGA_SAT | Arm velocity at its limit |
| 0x40 | ACCEL_CLIP | Last `CMD_ACCEL` was clipped |
| 0x80 | RX_ERROR | At least one corrupt or unknown frame since the previous reply |

**PC loop** (`HardwareFurutaEnv.step`, 50 Hz):
1. Send `CMD_ACCEL(action·a_max)` as soon as `step()` is called.
2. Sleep until the next 20 ms tick.
3. Send `CMD_PING`; the reply becomes the observation.

Policy compute time acts as actuation delay, which the 0–20 ms domain randomisation
covers. `info` adds these fields:
- `jitter`
- `policy_latency`
- `cmd_rtt`
- `mcu_dt` (MCU time between observations)
- `overrun`
- `flags`
- `estop`

**reset():**
1. Arm the MCU if it has just booted.
2. PD-home the arm to θ = 0 (≤ 2 rad/s, ≤ 15 rad/s²) while the arm actively damps the
   pendulum (u = k·α̇·cos α removes energy).
3. Wait until everything has been still and hanging for 1 s (30 s timeout, then a
   warning).
4. Send `CMD_RESET` to re-zero θ.

## Calibration

1. **Mechanics.** Measure the pendulum mass `m_p` (scale), length `L_p` and pivot→COM
   distance `l_p`. Find `l_p` by balancing the rod on an edge. Measure the arm length
   `r_arm` (motor axis → pendulum joint).
2. **Signs.** With the pendulum hanging still, power up and run
   `uv run python scripts/sysid.py sign-check --port /dev/ttyUSB0`.
   - Expected: θ increases. Otherwise flip `DIR_INVERT`.
   - Expected: the hanging pendulum first swings to **positive** δ = α − π, because
     positive arm acceleration makes an upright pendulum fall toward negative α.
     Otherwise flip `ENC_INVERT`.
   - Also check `MICROSTEPS`: command one arm revolution and confirm that it is one.
3. **Encoder zero.** If the encoder slips or misses counts, use `ResetConfig(rezero_encoder=True)`.
   It re-zeroes at every reset, once the pendulum has settled hanging.
4. **Free-swing system identification.** Lift the pendulum to 60–90° and run:
   ```bash
   uv run python scripts/sysid.py record swing.csv --port /dev/ttyUSB0 --duration 30
   uv run python scripts/sysid.py fit swing.csv --m-p <kg> --L-p <m> [--l-p <m>] [--J-p-com <kg m^2>]
   ```
   The fit simulates `FurutaSim` with the arm locked and least-squares matches the
   decaying swing. It reports:
   - ω_n, b_p/J_p and c_p/J_p;
   - J_p as implied by ω_n, compared with the J_p of the mass/length model (a mismatch
     of more than a few % means `l_p` or `J_p_com` is wrong; it also prints the `l_p`
     that would explain ω_n);
   - suggested `FurutaParams` values.

   Put the results into `furuta/sim/params.py`. The placeholders there are replaced by
   agreement, see the README conventions. A self-test on synthetic data is
   `uv run python scripts/sysid.py synthetic`, which recovers b_p and c_p to within about 1 %.
5. **Actuator.** Check that the motor reaches 20 rad/s at 50 rad/s² with the arm attached
   and without skipping steps. Mark the arm's centre, swing hard, and check that it comes
   back to the mark. If it does not, lower `OMEGA_MAX` / `A_MAX` in **both** the firmware
   and `FurutaParams`, or raise the driver current.

## Running the 20 trials

```bash
uv add pyserial                       # once
# dry run of the identical pipeline on SimTransport (virtual time, encoder quantisation):
uv run python scripts/hw_trials.py --method lqr --sim --trials 20
# hardware (power up with the pendulum hanging and the arm on its centre mark):
uv run python scripts/hw_trials.py --method lqr    --port /dev/ttyUSB0 --pause
uv run python scripts/hw_trials.py --method sac_dr --checkpoint results/sac/furuta_dr/seed1/best.pt --port /dev/ttyUSB0
uv run python scripts/hw_trials.py --method pilco  --checkpoint results/pilco/swingup/seed0/policy.pt --port /dev/ttyUSB0
```

Each trial homes and settles automatically, then runs for 10 s. Outputs go to
`results/hardware/<method>_hw_<time>/`:
- `trials.csv`: success, time to balance, return, arm violation, max |θ|, settle status,
  jitter, MCU dt, overruns, flags seen;
- `summary.json`;
- `trajectories.npz`.

By default (`--kick-steps 3`), a policy is given a 3-step 0.3·a_max arm pulse when the
pendulum starts perfectly still. The energy swing-up pumps with sign(α̇ cos α), which is
0 at rest, and on hardware there is no initial-state noise to break the symmetry. Use
`--kick-steps 0` to disable the pulse. Press Ctrl-C to send an E-stop.

## Safety checklist (every session)

- [ ] Motor supply has a reachable **physical power switch**. Software E-stops are a
      second line of defence only.
- [ ] Driver **current limit** is set (A4988/DRV8825: Vref pot; TMC2209: Vref or UART) to at
      most the motor's rated current. Start low.
- [ ] E-stop button is wired (NC). Pressing it stops the arm and the LED blinks fast.
- [ ] Arm travel is clear for ±200°, the base is clamped, no one's hands are in the
      pendulum's swing radius, and safety glasses are on during swing-up.
- [ ] Software arm limit: `THETA_LIMIT` = 3.6 rad in the firmware. The env terminates at π.
      If the encoder cable is shorter, lower both.
- [ ] Watchdog check: unplug USB or kill the script mid-motion. The arm must stop within
      about 0.5 s.
- [ ] Power up with the pendulum hanging still (encoder zero) and the arm on its centre mark.
- [ ] After any E-stop, skipped steps or arm-limit fault: power down or re-centre the arm by
      hand before resetting. θ is open-loop.
- [ ] Run `--sim` first for any new controller. The first hardware trials use `--pause`.
