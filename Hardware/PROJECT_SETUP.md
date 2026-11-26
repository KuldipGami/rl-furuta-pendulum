# Rotary Inverted Pendulum — Project Setup

A stepper-driven rotary inverted pendulum (Furuta pendulum) built with an ESP32, a DRV8825 stepper driver and a 600 PPR rotary encoder. The stepper rotates an arm that carries the encoder, and a 3D-printed stick hangs from the encoder shaft. The firmware swings the stick up and balances it upright by moving the arm back and forth.

---

## Contents

1. [Project status](#1-project-status)
2. [Hardware list](#2-hardware-list)
3. [Mechanical build](#3-mechanical-build)
4. [Electronics and wiring](#4-electronics-and-wiring)
5. [Driver setup: Vref and microstepping](#5-driver-setup-vref-and-microstepping)
6. [Software setup](#6-software-setup)
7. [Sketches in this project](#7-sketches-in-this-project)
8. [Bring-up procedure (step by step)](#8-bring-up-procedure-step-by-step)
9. [Inverted pendulum firmware](#9-inverted-pendulum-firmware)
10. [Tuning](#10-tuning)
11. [Troubleshooting](#11-troubleshooting)
12. [Safety notes](#12-safety-notes)
13. [Folder layout](#13-folder-layout)

---

## 1. Project status

| Part | Status |
|---|---|
| Stepper motor + DRV8825 + expansion board | ✅ Working (after the SLP/RST fix, see [4.3](#43-expansion-board-quirks-important)) |
| 1/16 microstepping | ✅ Working |
| 600 PPR encoder on ESP32 | ✅ Working |
| Encoder → motor follow test | ✅ Written and compiled |
| Swing-up + balance firmware | ⚠️ Runs and tries to swing up, but **does not reach upright / balance yet** — see [11.4](#114-pendulum-will-not-swing-up-or-balance) |
| Shaft connector set screw | ❌ Missing — round Ø5.2 hole only, can slip on the shaft |

---

## 2. Hardware list

| Item | Notes |
|---|---|
| ESP32 NodeMCU (ESP32 Dev Module) | USB-UART chip: Silicon Labs CP210x |
| DRV8825 stepper driver module | Pololu-style carrier with 1.5 kΩ resistor on FAULT |
| DRV8825/A4988 driver expansion board | 8–35 V input, 3 DIP switches for microstepping, socket only labels **Vin** |
| NEMA 17 stepper motor | 1.8° (200 steps/rev), 4 wires |
| 600 PPR incremental rotary encoder | e.g. LPD3806-600BM-G5-24C, **NPN open-collector**, 6 mm shaft, Ø20 boss |
| 12 V power supply | ≥ 2 A recommended |
| 3D-printed parts | `3D parts/` folder (STEP files) |
| 3 × M3 bolts | Encoder → shaft connector |
| M3 set screw (recommended) | To lock the connector on the motor shaft (not yet in the design) |
| Optional: 2 × 4.7 kΩ resistors | Stronger encoder pull-ups to 3V3 |
| Jumper wires, multimeter, small screwdriver | Multimeter is required for Vref |

---

## 3. Mechanical build

### 3.1 Configuration

```
                 encoder stick (pendulum)
                        │  swings in a vertical plane
                        │  tangential to the arm's rotation
            ┌───────────●───── encoder shaft (horizontal axis)
            │  encoder  │
            │  body     │  ← bolted to "Stepper shaft connector"
            └─────┬─────┘
                  │  connector (rotates with the shaft)
              ════╪════  motor shaft (vertical)
              ┌───┴───┐
              │ NEMA17│  motor stands upright, shaft pointing UP
              └───────┘
```

- The motor turns the connector about a **vertical** axis.
- The encoder body is bolted to the connector, so the **encoder measures the stick angle relative to the arm**, which is exactly what the controller needs.
- The stick hangs **≈ 50.5 mm** from the motor axis and swings in the plane perpendicular to the arm.

### 3.2 Parts (dimensions taken from the STEP files)

**Stepper shaft connector new** (current design)

| Feature | Value |
|---|---|
| Motor shaft hole | Ø5.2 mm, 33 mm deep, **round (no D-flat, no set screw)** |
| Shaft collar | Ø18 × 30 mm |
| Encoder plate | 5 mm thick, vertical, encoder axis horizontal |
| Encoder boss hole | Ø20.7 mm |
| Encoder mounting holes | 3 × Ø3.4 mm (M3) at (±13, +7.3) and (0, −15) mm from encoder centre |
| Encoder axis height | 106.2 mm in part coordinates (≈ 30 mm above shaft hole top) |

The older `Stepper shaft connector` is the same part with only an **8 mm deep** shaft hole and no collar.

**Encoder stick**

| Feature | Value |
|---|---|
| Hub | Ø11.3 × 35 mm, Ø6.2 hole 20 mm deep for the encoder shaft |
| Stick bar | 8 × 8 mm, from the pivot down to ~96 mm below it |
| Distance motor axis → stick | **≈ 50.5 mm** (`ARM_RADIUS` in the firmware) |
| Mass | ~10 g (light — see [11.4](#114-pendulum-will-not-swing-up-or-balance)) |

### 3.3 Assembly notes

1. Push the connector onto the motor shaft and **leave a 1–2 mm gap** between the collar and the motor face. The collar rotates, the motor face does not, so they must not rub.
2. **Lock the connector to the shaft.** Recommended design change: a radial M3 hole through the collar about 10 mm above its bottom (Ø2.8–3.0 to self-tap, or Ø3.4 + M3 nut trap 5.7 mm A/F × 2.5 mm). Alternatively a D-flat in the hole about 2.2 mm from the centre. A slipping connector makes the arm angle wrong.
3. Bolt the encoder to the connector plate with 3 × M3.
4. Push the stick hub onto the encoder shaft.
5. Check clearances: the stick's lowest point is ~33 mm **below** the motor's front face and ~46 mm from the motor axis. The motor mount/base must not stick out that far near the top of the motor.
6. **Encoder cable:** the encoder rotates with the arm, so its cable twists. Leave enough slack for **±180°** of arm rotation.

---

## 4. Electronics and wiring

### 4.1 Wiring overview

```
 12 V PSU ──(+)──► Expansion board V+ / VCC
          ──(−)──► Expansion board GND ─────────────────┐
                                                        │ common ground
 Expansion board motor header ──► NEMA17 (A1/A2 = coil 1, B1/B2 = coil 2)
                                                        │
 ESP32 NodeMCU                                          │
   D26 ───────────────────────► STEP  (expansion board) │
   D27 ───────────────────────► DIR   (expansion board) │
   D25 ───────────────────────► EN    (expansion board) │
   GND ─────────────────────────────────────────────────┘
   3V3 ───────────────────────► DRV8825 SLP + RST (jumper, see 4.3)

   D32 ◄────────────────────── Encoder A (green)
   D33 ◄────────────────────── Encoder B (white)
   VIN (5 V from USB) ────────► Encoder VCC (red)
   GND ───────────────────────► Encoder GND (black)
   (D4 ◄───────────────────── Encoder Z (yellow), optional, only used by EncoderTest)

 ESP32 is powered from USB. Never connect the 12 V supply to the ESP32.
```

### 4.2 Pin table

| Signal | ESP32 pin (board label) | GPIO | Notes |
|---|---|---|---|
| STEP | D26 | 26 | |
| DIR | D27 | 27 | |
| EN | D25 | 25 | Active **LOW** (LOW = driver on) |
| Encoder A | D32 | 32 | `INPUT_PULLUP` |
| Encoder B | D33 | 33 | `INPUT_PULLUP` |
| Encoder Z | D4 | 4 | Optional |
| Status LED | — | 2 | On-board LED |

On the NodeMCU the number after **D** is the GPIO number (D26 = GPIO 26). Use only the number in code (`26`, not `D26`).

**Pins to avoid:** D0, D2, D5, D12, D15 (boot strapping), D1/D3 (USB serial), D6–D11 (internal flash — never use), D34–D39 (input-only, no internal pull-ups).

### 4.3 Expansion board quirks (important)

1. **Driver orientation.** The socket only labels **Vin**. The DRV8825's **VMOT** pin (pin names are printed on the underside of the module) goes into the **Vin** corner. VMOT sits at the same end as EN, on the opposite row. The chip faces up. Inserting the driver rotated by 180° destroys it.

   ```
      DRV8825 (chip side up)
      EN    ●  ●  VMOT   ← into "Vin"
      M0    ●  ●  GND
      M1    ●  ●  B2
      M2    ●  ●  B1
      RST   ●  ●  A1
      SLP   ●  ●  A2
      STEP  ●  ●  FAULT
      DIR   ●  ●  GND
   ```

2. **SLP and RST are not pulled HIGH by this board.** With SLP LOW the DRV8825 sleeps: Vref reads 0 V and the motor is dead. **Fix:** jumper the driver's **SLP and RST** pins together and connect them to **ESP32 3V3**.
3. **The "V" pins are 5 V for A4988s.** On the A4988 that socket position is VDD (logic supply). On the DRV8825 it is the FAULT output, protected by a 1.5 kΩ resistor, so the 5 V there is harmless. Leave it alone, and never connect it to ESP32 GPIOs.
4. **DIP switches** set M0/M1/M2. Check that they actually work (see [8, step 4](#8-bring-up-procedure-step-by-step)). If they don't, wire the M pins directly to 3V3 the same way as SLP.

### 4.4 Power

| Item | Value |
|---|---|
| DRV8825 minimum | 8.2 V |
| Expansion board maximum | 35 V (check the capacitor rating) |
| Used | **12 V** (24 V gives more torque at speed) |
| Supply current | 12 V 2 A is plenty for one NEMA 17 |

The motor's rated voltage (e.g. 2.8 V) does not matter, because the DRV8825 limits the current.

**Never plug in or unplug the motor while it is powered.** That can destroy the driver instantly.

### 4.5 Encoder output type check

The encoder must be **NPN open-collector** (it only pulls the line to GND, and the ESP32's pull-up provides 3.3 V). Check before connecting A/B:

1. Power the encoder from 5 V with A and B **not connected**.
2. Measure A to GND while slowly turning the shaft.
3. Always about 0 V → open-collector, safe to connect. Jumps to about 5 V → voltage-output type, which needs a divider or level shifter.

---

## 5. Driver setup: Vref and microstepping

### 5.1 Current limit (Vref)

`Current limit = Vref × 2`

1. Power on with 12 V (SLP/RST jumper to 3V3 in place).
2. Put the multimeter's black probe on GND and the red probe on the **metal top of the potentiometer**.
3. Turn the pot slowly. The direction varies between clones, so sweep both ways.

| Motor rated current | Vref |
|---|---|
| 1.0 A | 0.50 V |
| 1.2 A | 0.60 V ← **current setting** |
| 1.5 A | 0.75 V (max without heatsink) |
| 1.7 A | 0.85 V |
| 2.0 A | 1.00 V (heatsink + airflow) |

A warm driver is normal; too hot to touch means Vref is too high.

### 5.2 Microstepping (DIP switches)

| M0 | M1 | M2 | Mode | Steps/rev | `MICROSTEPS` |
|---|---|---|---|---|---|
| OFF | OFF | OFF | Full | 200 | 1 |
| ON | OFF | OFF | 1/2 | 400 | 2 |
| OFF | ON | OFF | 1/4 | 800 | 4 |
| ON | ON | OFF | 1/8 | 1600 | 8 |
| **OFF** | **OFF** | **ON** | **1/16** | **3200** | **16** ← **used** |
| ON | ON | ON | 1/32 | 6400 | 32 |

`MICROSTEPS` in every sketch **must match** the switches. Full step works, but it is rough and makes the pendulum shake.

---

## 6. Software setup

1. Install **Arduino IDE 2.x**.
2. **File → Preferences → Additional boards manager URLs**:
   ```
   https://espressif.github.io/arduino-esp32/package_esp32_index.json
   ```
3. **Tools → Board → Boards Manager** → install **esp32 by Espressif Systems** (tested with **3.3.13**).
4. **Tools → Board → esp32 → ESP32 Dev Module**.
5. **Tools → Port →** the CP210x COM port (check Device Manager → Ports if unsure).
6. Serial Monitor at **115200 baud**. Commands are a single letter followed by Enter.

No extra libraries are needed. The encoder decoding and step generation are written from scratch.

**If an upload fails** with "Failed to connect" or "Wrong boot mode": click Upload, and when the output shows `Connecting.....`, hold the **BOOT** button until it starts writing.

### Command-line build (optional)

The Arduino IDE ships `arduino-cli`:

```powershell
& "$env:LOCALAPPDATA\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --fqbn esp32:esp32:esp32 InvertedPendulum
```

---

## 7. Sketches in this project

Each sketch lives in its own folder (Arduino requires folder name = file name).

| Sketch | Purpose | Hardware needed |
|---|---|---|
| `ProjectCheck/` | Slow STEP toggle (1 Hz) for measuring EN/DIR/STEP with a multimeter | Driver + motor |
| `StepperDiagnostic/` | Interactive motor test: single steps, revolutions, continuous run, speed test | Driver + motor |
| `EncoderTest/` | Encoder count, angle, RPM, missed-pulse errors, Z index | Encoder |
| `EncoderFollow/` | Motor copies the encoder angle 1:1 | Driver + motor + encoder |
| `InvertedPendulum/` | Calibration, swing-up and balancing | Full build |

### StepperDiagnostic commands

| Key | Action |
|---|---|
| `r` / `l` | Run forward / backward continuously |
| `x` | Stop (smooth deceleration). Any other command also stops a run, except `+ - h` |
| `f` / `b` | 1 revolution forward / backward |
| `s` | Single (micro)step |
| `+` / `-` | Speed ±30 RPM (works while running) |
| `t` | Speed test 60 → 600 RPM (find the stall speed) |
| `e` / `d` | Enable / disable driver |
| `h` | Help |

### EncoderTest

Prints `Count | Rev | Angle | RPM | A B | Errors`. `z` resets the count. One shaft revolution = **±2400 counts** (600 PPR × 4). Errors should stay at 0.

### EncoderFollow commands

| Key | Action |
|---|---|
| `z` | Zero encoder and motor at the current position |
| `i` | Invert direction |
| `+` / `-` | Max motor speed ±60 RPM |
| `e` / `d` | Enable / disable driver |

---

## 8. Bring-up procedure (step by step)

Do these in order. Each step isolates one part of the system.

1. **Driver in socket**: VMOT in the Vin corner, power off.
2. **SLP + RST → 3V3** jumper.
3. **Power on 12 V, set Vref** to 0.6 V (or rated current ÷ 2).
4. **Upload `StepperDiagnostic`**, DIP = M2 ON only.
   - At start-up the shaft locks, turns 1 revolution forward, then 1 back.
   - Type `f` → **exactly 1 revolution**. About 16 revolutions means the DIP switches aren't working.
   - `r`, `+`, `x` → smooth continuous running.
5. **Upload `EncoderTest`** (motor not needed).
   - Turn by hand: the count changes smoothly and Errors = 0.
   - One revolution = ±2400.
6. **Upload `EncoderFollow`**.
   - Turn the encoder: the motor copies it. Use `i` if it goes the wrong way.
7. **Assemble the pendulum** (section 3), with cable slack for ±180°.
8. **Upload `InvertedPendulum`** and follow section 9.

---

## 9. Inverted pendulum firmware

File: `InvertedPendulum/InvertedPendulum.ino`

### 9.1 How it works

```
           ┌────────────┐  every 1 ms   ┌──────────────────┐
 encoder ─►│  observer  │──────────────►│  mode controller │──► arm acceleration u
 (ISR)     │ stick angle│  angle+speed  │ SWING / BALANCE  │          │
           └────────────┘               └──────────────────┘          ▼
                                                             arm speed += u·dt
                                                                      │
                               40 kHz timer ISR ◄─────────────────────┘
                               (phase accumulator → STEP pulses)
```

- **Step generator:** a 40 kHz hardware-timer interrupt with a 32-bit phase accumulator. Each overflow produces one STEP pulse (25 µs wide). Maximum is 20 000 steps/s; the arm is limited to 25 rad/s (~240 RPM). The step count is the arm angle.
- **Encoder:** interrupts on both A and B edges, decoded with a quadrature table (×4).
- **Observer:** a model-based estimator that gives a smooth stick angle and angular speed from the quantized encoder (bandwidth 60 rad/s).
- **Control loop:** 1 kHz, runs in `loop()`.

### 9.2 Model

The arm acceleration `u` is the control input. With the stick angle ψ measured from hanging down (positive = toward the arm's forward direction):

```
ψ'' = −a·sin ψ − b·cos ψ · u          a = m·g·l / J      b = r·a / g
```

- `a` is measured during calibration from the swing period: `a = (2π / T)²`.
- `r` = `ARM_RADIUS` = 0.0505 m.
- Near upright (α = ψ − π): `α'' = a·α + b·u`, and the arm obeys `θ'' = u`.

### 9.3 Calibration (automatic before the first start, or `c`)

1. The arm homes to the centre and waits for the stick to hang **still** for 1.5 s. Encoder zero = hanging down.
2. **Kick test:** arm accelerates forward at 200 rad/s² for 50 ms, then decelerates (arm moves about 30°). The hanging stick lags behind, and the sign of that movement sets `encSign`.
3. **Period measurement:** rising zero crossings over 3 s → `a`. If fewer than 3 swings are seen, it uses `DEFAULT_A = 150`.
4. Gains are computed (9.4), the arm returns to the centre, and the hanging position is zeroed again.

Example output:
```
Kick test: encoder moved -74 counts
Swing period 0.512 s  ->  a = 150.6 1/s^2
Encoder sign 1 | a=150.6 b=0.775 | gains K1=... K2=... K3=... K4=...
```

### 9.4 Balance controller (pole placement)

`u = K1·θ + K2·θ' + K3·α + K4·α'`, with the closed-loop poles at **−4, −6, −20, −25 rad/s** (`POLES`). The gains are calculated on the ESP32 from the measured `a` and `b`:

```
(s−p1)(s−p2)(s−p3)(s−p4) = s⁴ + c3·s³ + c2·s² + c1·s + c0
K1 = c0 / a      K2 = c1 / a
K4 = −(c3 + K2) / b      K3 = −(c2 + a + K1) / b
```

In simulation this was stable for `a` from 100 to 220 with ±15 % error in the estimate.

### 9.5 Swing-up (energy control)

Normalized energy `E = ψ'²/(2a) + 1 − cos ψ` (0 = hanging at rest, 2 = upright at rest).

```
u = sign(−ψ'·cos ψ) · min(U, 3·U·max(0, E_target − E))  −  30·θ − 12·θ'
```

- Pumps energy in phase with the swing until `E` reaches `energyTarget` (2.2).
- The `−30θ − 12θ'` term keeps the arm near the centre (cable).
- A kick starts the motion when the stick is at rest.
- **Catch:** switch to BALANCE when within **20°** of upright. **Fall:** back to SWING if more than **40°** away.

### 9.6 Modes

| Mode | Meaning |
|---|---|
| `IDLE` | Driver on, arm held still |
| `SWING_UP` | Energy pumping |
| `BALANCE` | Pole-placement controller active (on-board LED on) |
| `WAIT_CATCH` | Balance-only mode: arm held at the centre, waiting for you to lift the stick |
| `STOPPING` → `HOMING` | Decelerate, then return the arm to the centre |

### 9.7 Commands

| Key | Action |
|---|---|
| `s` | Swing up + balance (calibrates first if needed); swings up again after a fall |
| `b` | Balance only: lift the stick upright by hand, the motor takes over within 20° |
| `x` | Stop and return the arm to the centre |
| `c` | Calibrate (stick must hang still) |
| `+` / `-` | Swing-up strength ±25 rad/s² (50–300, default 150) |
| `>` / `<` | Energy target ±0.1 (1.8–3.0, default 2.2) |
| `d` | Disable driver (arm free) |
| `e` | Enable driver; **the current arm position becomes the centre** |
| `t` | Telemetry on/off |
| `h` | Help |

### 9.8 Serial output

```
BALANCE    | stick     0.8 deg from upright | arm    -3.2 deg | arm speed   0.15 rad/s | energy 2.00/2.2
  swing peak 132.0 deg (180 = upright) | arm 45.2 deg | energy 1.65
Caught - BALANCING
Stick fell
!! Arm limit reached - stopping
```

### 9.9 First run

1. Upload, then open Serial Monitor.
2. `d` → turn the arm by hand so the encoder cable is relaxed → `e`.
3. Let the stick hang still.
4. **`b` first** (balance by hand) to test balancing on its own.
5. Then **`s`** for automatic swing-up.
6. `x` to stop.

---

## 10. Tuning

All settings are at the top of `InvertedPendulum.ino`.

| Constant | Default | Effect |
|---|---|---|
| `MICROSTEPS` | 16 | Must match DIP switches |
| `ARM_RADIUS` | 0.0505 m | Motor axis → stick distance. Change if the parts change |
| `V_MAX` | 25 rad/s | Arm speed limit |
| `U_MAX` | 400 rad/s² | Arm acceleration limit. Lower it if the motor loses steps |
| `POLES` | −4, −6, −20, −25 | Faster (more negative) = stiffer balance, but needs more acceleration |
| `OBS_W` | 60 rad/s | Speed estimator bandwidth. Higher = faster but noisier |
| `CATCH_DEG` / `FALL_DEG` | 20° / 40° | When balancing starts / gives up |
| `ARM_LIMIT_DEG` | 180° | Safety stop for the cable |
| `energyTarget` | 2.2 | Swing-up energy goal (`<` `>` keys) |
| `swingAccel` | 150 rad/s² | Swing-up strength (`+` `-` keys) |
| `SWING_KC` / `SWING_KCD` | 30 / 12 | Arm centering during swing-up. Higher = smaller arm travel, slower swing-up |
| `DEFAULT_A` | 150 | Used if the period can't be measured |
| `PEND_A_OVERRIDE` | 0 | Set > 0 to force a value of `a` and skip measuring |

---

## 11. Troubleshooting

### 11.1 Motor

| Symptom | Cause / fix |
|---|---|
| Vref reads 0 V | Driver asleep: SLP/RST → 3V3. Or no 12 V on VMOT, or a dead driver |
| Shaft not locked, no movement | Vref ≈ 0, SLP/RST low, driver orientation, or no common GND |
| Buzzes but doesn't turn | Coil pairs mixed. Check with a multimeter (≈ 1–5 Ω per coil): one coil on A1/A2, the other on B1/B2 |
| Rough / jerky | Full step. Use 1/16 microstepping |
| 16× too many turns | DIP switches don't work. Wire M2 to 3V3 |
| Skips at speed | Lower the speed, raise Vref to 0.7–0.8 V, or use 24 V |
| Driver very hot | Vref too high, or no heatsink |

### 11.2 Encoder

| Symptom | Cause / fix |
|---|---|
| Count never changes, A=B=1 | No encoder power (VIN → red) or no GND |
| Count jitters ±1 | Only one channel connected |
| 600 or 1200 per rev instead of 2400 | Different PPR model, or one channel missing |
| Errors increase at speed | Noise or weak pull-ups: add 4.7 kΩ from D32/D33 to 3V3, keep wires away from motor wires |

### 11.3 ESP32

| Symptom | Fix |
|---|---|
| Upload "Failed to connect" | Hold BOOT during `Connecting.....` |
| `core.a: No such file or directory` when compiling | Build-cache clash (IDE and CLI building at once). Compile again |
| Boot loop after rewiring | A strapping pin (D12, D0, D2, D15) is pulled the wrong way |

### 11.4 Pendulum will not swing up or balance

Current issue: the motor tries, but the stick never ends up balanced. Find out which stage fails:

1. **Friction test** — driver disabled (`d`), lift the stick to horizontal and release it.
   - Stops after 1–2 swings → the encoder bearing friction is too high for the ~10 g stick. **Add 10–20 g at the bottom of the stick** (M5 nut/bolt or washers), then `c` to recalibrate. This is the most likely cause.
2. **Balance only (`b`)** — lift it by hand.
   - Holds → balancing works; tune the swing-up.
   - "Caught" then falls straight away → check that the connector isn't slipping on the shaft (no set screw yet), and check the calibration output.
3. **Swing-up (`s`)** — read the `swing peak` lines:

| What you see | Try |
|---|---|
| Peaks stop growing at 120–160° | `>` (higher energy target) or `+` |
| Peaks stay below 90° | `+` several times; otherwise friction (step 1) |
| Reaches ~180° but no "Caught" | `<` (arriving too fast) |
| "Arm limit reached" | `-`, and check the cable |
| Motor stalls during swings | Raise Vref or use 24 V; lower `U_MAX` |

Information to collect when asking for help: the calibration output, a few `swing peak` lines, telemetry lines during balancing, and the friction-test swing count.

---

## 12. Safety notes

- Switch power off before inserting or removing the driver, or connecting or disconnecting the motor.
- Check the driver orientation (VMOT → Vin) every time before applying power.
- Keep 12 V away from all ESP32 pins. ESP32 GPIOs are 3.3 V only.
- Be careful with the multimeter probe or screwdriver on the pot: shorting neighbouring pins can kill the driver.
- The arm can move fast and suddenly. Keep fingers and loose cables clear, and press `x` (or `d`) to stop.
- The encoder cable twists with the arm. The firmware stops at ±180°, but leave slack anyway.

---

## 13. Folder layout

```
Claude/
├── PROJECT_SETUP.md                       ← this file
├── 3D parts/
│   ├── Stepper shaft connector new.STEP   ← current connector (33 mm shaft engagement)
│   ├── Stepper shaft connector.STEP       ← old connector (8 mm engagement)
│   └── encoder stick.STEP                 ← pendulum stick
├── ProjectCheck/ProjectCheck.ino          ← slow STEP/DIR/EN multimeter check
├── StepperDiagnostic/StepperDiagnostic.ino← interactive motor test
├── EncoderTest/EncoderTest.ino            ← encoder test
├── EncoderFollow/EncoderFollow.ino        ← motor follows encoder
└── InvertedPendulum/InvertedPendulum.ino  ← swing-up + balance
```
