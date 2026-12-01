// FurutaRL - rotary inverted (Furuta) pendulum: run an RL policy on the laptop over USB serial.
// ESP32 + DRV8825 stepper + 600 PPR encoder. Built on Hardware/InvertedPendulum/InvertedPendulum.ino:
// the step generator, encoder ISR, observer, calibration, arm-limit stop, 1 kHz loop and the
// swing-up/balance controller are that sketch's proven code, unchanged except where marked "PC:".
//
// ---------------------------------------------------------------------------------------------
// Purpose
//   The laptop (furuta/hardware/serial_env.py, HardwareFurutaEnv) sends an arm ACCELERATION every
//   20 ms; this firmware integrates it into the arm velocity at 1 kHz (exactly like the user's
//   controlStep(): armVel += u*dt, |u| <= A_MAX, |armVel| <= OMEGA_MAX) and replies with the
//   state [theta, alpha, theta_dot, alpha_dot]. The user's own swing-up/balance controller is still
//   available through the text commands for comparison runs.
//
// Wiring (Hardware/PROJECT_SETUP.md)
//   Driver:  STEP -> D26   DIR -> D27   EN -> D25 (active LOW)   GND -> GND
//            Driver SLP + RST -> 3V3, Vref 0.6 V, 12 V supply
//            DIP switches: M0 OFF, M1 OFF, M2 ON  (1/16 microstep = 3200 steps/rev, must match MICROSTEPS)
//   Encoder: A (green) -> D32   B (white) -> D33   VCC (red) -> VIN   GND (black) -> GND  (2400 counts/rev)
//   LED:     D2
//   There is NO E-stop button: unplug the 12 V supply to stop the motor in an emergency.
//   The encoder cable twists with the arm: the arm is stopped beyond +/-ARM_LIMIT_DEG (180 deg).
//
// Serial: 921600 baud. One stream carries two things:
//   * binary protocol frames from the PC (every frame starts with the byte 0xA5), and
//   * the user's text commands: ONE letter followed by Enter (Serial Monitor line ending must be
//     "Newline", "Carriage return" or "Both NL & CR"; a bare letter without a line end is ignored,
//     so that bytes of a corrupted binary frame can never start the motor):
//       s = swing up + balance (calibrates first if needed)   b = balance only (lift stick by hand)
//       x = stop and return the arm to the centre             c = calibrate (stick must hang still)
//       + / - = stronger / weaker swing-up                    < / > = energy target
//       d = disable driver (motor free; latches FLAG_ESTOP)   e = enable driver (here = centre)
//       t = telemetry on/off                                  h = help
//
// PC mode
//   * Any valid binary frame switches to mode PC (a running swing-up/balance is stopped: the arm
//     brakes to rest at A_MAX unless the PC commands otherwise) and is answered with exactly one
//     MSG_STATE echoing its seq.
//   * While a valid frame has arrived in the last PC_QUIET_MS (1 s), ALL text output (telemetry,
//     swing-peak prints, messages) is suppressed and text commands are ignored, because the PC's
//     parser shares the stream. After 1 s of silence the text interface works again (the arm is
//     at rest by then: the watchdog stopped it).
//   * The PC homes the arm and settles the pendulum itself (CMD_ACCEL + CMD_PING), then sends
//     CMD_RESET (optionally RESET_REZERO_ENCODER) to start each episode, then one CMD_ACCEL per step.
//   * Boot: driver DISABLED, FLAG_BOOT set, motion commands ignored until the first CMD_RESET
//     (which enables the driver; the arm position at that moment becomes theta = 0). The
//     pendulum should hang still at power-up: that encoder count reads alpha = pi.
//   * Opening the serial port resets the ESP32 (DTR). Values measured by the 'c' command are
//     therefore lost when the PC connects: copy them into ENC_SIGN / PEND_A and re-flash.
//
// Protocol (must match furuta/hardware/protocol.py byte for byte; that file is the source of truth)
//   Frame: A5 5A type seq len payload[len] crc16(LE); little-endian fields; CRC-16/CCITT-FALSE
//          (poly 0x1021, init 0xFFFF, no reflection, no final XOR) over type, seq, len, payload.
//   SYNC1/SYNC2 = 0xA5/0x5A    MAX_PAYLOAD = 32
//   PC -> MCU:  CMD_ACCEL 0x01 (float32 rad/s^2, len 4)   CMD_RESET 0x02 (uint8 options, len 1)
//               CMD_ESTOP 0x03 (len 0)   CMD_PING 0x04 (len 0)   CMD_STOP 0x05 (len 0)
//   MCU -> PC:  MSG_STATE 0x81, len 21: uint32 t_us, float32 theta, alpha, theta_dot, alpha_dot, uint8 flags
//   CMD_RESET options: RESET_REZERO_ENCODER 0x01
//   Flags: BOOT 0x01  ESTOP 0x02  ARM_LIMIT 0x04  WATCHDOG 0x08  STOP 0x10  OMEGA_SAT 0x20
//          ACCEL_CLIP 0x40  RX_ERROR 0x80
//   Firmware limits mirrored in furuta/hardware/sim_transport.py FirmwareConfig:
//     A_MAX = 400 rad/s^2, OMEGA_MAX = 25 rad/s, THETA_LIMIT = pi (ARM_LIMIT_DEG), FAULT_DECEL = 400,
//     RECOVERY_OMEGA = 2 rad/s, WATCHDOG_MS = 100, ENC_CPR = 2400.
//
// State conventions (= the simulator's, README "Conventions")
//   theta     arm angle [rad] from the centre set by the last CMD_RESET (step count, open loop)
//   theta_dot commanded arm velocity [rad/s] (what the step generator runs at)
//   alpha     pendulum angle [rad], wrapped to (-pi, pi], 0 = upright, +/-pi = hanging
//   alpha_dot [rad/s]
//   alpha / alpha_dot come from the user's model-based observer (obsPsi, obsPsiD; psi = 0 hanging):
//     alpha = wrap(pi + ALPHA_SIGN * psi),  alpha_dot = ALPHA_SIGN * psi_dot   (see ALPHA_SIGN)
//   t_us = micros() when the reply is built.

#include <Arduino.h>
#include <string.h>

// ======================= pins =======================
#define STEP_PIN 26
#define DIR_PIN  27
#define EN_PIN   25
#define LED_PIN  2     // ON while balancing (user modes); PC mode: slow blink = BOOT, fast = ESTOP/ARM_LIMIT, on = armed
#define ENC_A    32
#define ENC_B    33

// ======================= hardware =======================
const int   MICROSTEPS    = 16;                 // must match DIP switches (M2 ON only = 16)
const float STEPS_PER_REV = 200.0f * MICROSTEPS;
const float ENC_CPR       = 600.0f * 4.0f;      // 600 PPR, x4 decoding
const float ARM_RADIUS    = 0.0505f;            // m, motor axis -> stick (from the 3D parts)
const float GRAVITY       = 9.81f;

// ======================= control settings =======================
const float    CTRL_DT        = 0.001f;         // control loop 1 kHz
const uint32_t CTRL_PERIOD_US = 1000;
const uint32_t STEP_TICK_HZ   = 40000;          // step generator timer (max 20000 steps/s)
const float    V_MAX          = 25.0f;          // arm speed limit, rad/s (~240 RPM)
const float    U_MAX          = 400.0f;         // arm acceleration limit, rad/s^2
const float    POLES[4]       = {-4.0f, -6.0f, -20.0f, -25.0f};  // balance controller closed-loop poles
const float    OBS_W          = 60.0f;          // speed estimator bandwidth, rad/s
const float    CATCH_DEG      = 20.0f;          // switch to balancing when stick is within this of upright
const float    FALL_DEG       = 40.0f;          // stick counted as fallen beyond this
const float    ARM_LIMIT_DEG  = 180.0f;         // safety stop (cable!)
float          energyTarget   = 2.2f;           // swing-up energy goal (2.0 = exactly upright), < / > keys
const float    SWING_KC       = 30.0f;          // keeps the arm near the centre during swing-up
const float    SWING_KCD      = 12.0f;
const float    PEND_A_OVERRIDE = 0.0f;          // set > 0 to skip measuring (a = (2*pi/period)^2)
float          swingAccel     = 150.0f;         // swing-up strength, rad/s^2 (+ / - keys)

// PC: pendulum constant a = m*g*l/J [1/s^2] used by the observer (and the balance gains) until 'c'
// measures it. SET THIS FROM THE 'c' CALIBRATION OUTPUT ("Swing period ... -> a = ...") and
// re-flash: the PC resets the board when it opens the port, so a measured value does not survive.
// Also used as the fallback when 'c' cannot measure the swing period (was DEFAULT_A = 150).
const float    PEND_A         = 118.7f;                // free-swing fit 2026-11-30 (sysid.py fit results/hardware/swing.csv)

// PC: encoder sign in the user's convention (stick angle psi positive in the arm's forward
// direction; kick test: encoder delta < 0 -> encSign = 1). FIXED at compile time so alpha cannot
// flip sign between boots. 'c' re-measures it and overrides it until the next reboot, and prints
// a warning if the measurement disagrees with this value (then fix it here and re-flash).
const int      ENC_SIGN       = -1;

// PC: sign between the user's psi and the simulator's alpha (alpha = wrap(pi + ALPHA_SIGN*psi)).
// Derivation: firmware model psi'' = -a sin(psi) - b cos(psi) u, so at hanging psi'' = -b u; the
// simulator at alpha = pi has alpha'' = +(m l r / J) u. Hence alpha - pi = -psi -> ALPHA_SIGN = -1.
// Check on the hardware with the sign-check script (positive arm acceleration must make the hanging
// pendulum's alpha_dot go positive, and an upright pendulum fall toward negative alpha); flip to +1
// only if that check fails.
const float    ALPHA_SIGN     = -1.0f;

// PC: protocol safety limits (mirror in sim_transport.py FirmwareConfig)
const float    A_MAX          = U_MAX;          // |CMD_ACCEL| clip, rad/s^2 (FLAG_ACCEL_CLIP)
const float    OMEGA_MAX      = V_MAX;          // |armVel| limit, rad/s (FLAG_OMEGA_SAT)
const float    THETA_LIMIT    = ARM_LIMIT_DEG * DEG_TO_RAD;  // arm limit, rad (FLAG_ARM_LIMIT)
const float    FAULT_DECEL    = U_MAX;          // braking at the arm limit / while BOOT or ESTOP (= user's STOPPING)
const float    RECOVERY_OMEGA = 2.0f;           // |armVel| cap while FLAG_ARM_LIMIT is latched, rad/s
const uint32_t WATCHDOG_MS    = 100;            // no valid frame for this long -> brake to rest at A_MAX
const uint32_t PC_QUIET_MS    = 1000;           // text output suppressed this long after a valid frame
const uint32_t RX_FRAME_TIMEOUT_MS = 20;        // drop a partial binary frame after this long
const uint32_t SERIAL_BAUD    = 921600;         // == furuta/hardware/transport.py SerialTransport

// ======================= protocol constants (== furuta/hardware/protocol.py) =======================
const uint8_t SYNC1 = 0xA5, SYNC2 = 0x5A;
const uint8_t CMD_ACCEL = 0x01, CMD_RESET = 0x02, CMD_ESTOP = 0x03, CMD_PING = 0x04, CMD_STOP = 0x05;
const uint8_t MSG_STATE = 0x81;
const uint8_t RESET_REZERO_ENCODER = 0x01;
const uint8_t FLAG_BOOT = 0x01, FLAG_ESTOP = 0x02, FLAG_ARM_LIMIT = 0x04, FLAG_WATCHDOG = 0x08,
              FLAG_STOP = 0x10, FLAG_OMEGA_SAT = 0x20, FLAG_ACCEL_CLIP = 0x40, FLAG_RX_ERROR = 0x80;
const uint8_t MAX_PAYLOAD = 32;
const uint8_t STATE_LEN = 21;                   // uint32 t_us, 4 x float32, uint8 flags

// ======================= step generator (hardware timer) =======================
hw_timer_t *stepTimer = nullptr;
volatile uint32_t stepPhaseInc = 0;    // speed: fraction of a step per tick, scaled to 2^32
volatile bool     stepDirFwd   = true;
volatile int32_t  stepPos      = 0;    // steps actually made
static uint32_t isrPhase = 0;
static bool isrStepHigh = false, isrDirPin = true, isrPending = false;

void ARDUINO_ISR_ATTR onStepTimer() {
  bool justLowered = false;
  if (isrStepHigh) {                       // finish the pulse started last tick (25 us wide)
    digitalWrite(STEP_PIN, LOW);
    isrStepHigh = false;
    justLowered = true;
  }
  bool fwd = stepDirFwd;
  if (fwd != isrDirPin) {                  // change DIR, first step in the new direction next tick
    digitalWrite(DIR_PIN, fwd ? HIGH : LOW);
    isrDirPin = fwd;
    isrPending = false;
    return;
  }
  uint32_t old = isrPhase;
  isrPhase += stepPhaseInc;
  if (isrPhase < old) isrPending = true;   // accumulator overflow = time for a step
  if (isrPending && !justLowered) {
    digitalWrite(STEP_PIN, HIGH);
    isrStepHigh = true;
    isrPending = false;
    stepPos += isrDirPin ? 1 : -1;
  }
}

void setArmVelocity(float v) {             // rad/s, signed
  float sps = fabsf(v) * STEPS_PER_REV / TWO_PI;
  float inc = sps / STEP_TICK_HZ * 4294967296.0f;
  if (inc > 2147483648.0f) inc = 2147483648.0f;
  if (v > 0) stepDirFwd = true;
  else if (v < 0) stepDirFwd = false;
  stepPhaseInc = (uint32_t)inc;
}

// ======================= encoder =======================
const int8_t QUAD_TABLE[16] = {0, 1, -1, 2, -1, 0, 2, 1, 1, 2, 0, -1, 2, -1, 1, 0};
volatile long    encCount = 0;
volatile uint8_t encState = 0;
portMUX_TYPE encMux = portMUX_INITIALIZER_UNLOCKED;

void ARDUINO_ISR_ATTR onEncoderEdge() {
  uint8_t s = (digitalRead(ENC_A) << 1) | digitalRead(ENC_B);
  portENTER_CRITICAL_ISR(&encMux);
  int8_t d = QUAD_TABLE[(encState << 2) | s];
  if (d != 2) encCount += d;
  encState = s;
  portEXIT_CRITICAL_ISR(&encMux);
}

long readEncoder() {
  portENTER_CRITICAL(&encMux);
  long c = encCount;
  portEXIT_CRITICAL(&encMux);
  return c;
}

// ======================= state =======================
enum Mode { IDLE, STOPPING, HOMING, WAIT_CATCH, SWING, BALANCE, PC_CTRL };   // PC: laptop in control
const char *MODE_NAMES[] = {"IDLE", "STOPPING", "HOMING", "WAIT_CATCH", "SWING_UP", "BALANCE", "PC"};
Mode mode = IDLE;

bool  driverEnabled = false;
bool  calibrated    = false;
bool  autoSwing     = true;     // after a fall: swing up again (s) or wait for the hand (b)
bool  telemetry     = true;
int32_t armZero     = 0;        // stepPos of the arm centre
long  encZero       = 0;        // encoder count with the stick hanging straight down
int   encSign       = ENC_SIGN; // makes the stick angle positive in the arm's forward direction
float pendA         = PEND_A;                         // m*g*l/J  (1/s^2)
float pendB         = ARM_RADIUS * PEND_A / GRAVITY;
float K1, K2, K3, K4;                                 // balance gains
float armVel        = 0;        // commanded arm speed, rad/s
float lastU         = 0;        // arm acceleration actually applied last cycle
float obsPsi = 0, obsPsiD = 0;  // estimated stick angle (0 = down) and speed

// PC: protocol state (mirrors sim_transport.py SimTransport)
uint8_t  pcLatched     = FLAG_BOOT;  // BOOT / ESTOP / ARM_LIMIT, cleared by CMD_RESET
bool     pcWatchdog    = false;      // cleared by CMD_ACCEL / CMD_RESET
bool     pcStop        = false;      // CMD_STOP active; cleared by CMD_ACCEL / CMD_RESET
bool     pcOmegaSat    = false;
bool     pcAccelClip   = false;      // last CMD_ACCEL was clipped
bool     pcRxError     = false;      // corrupt/unknown frame since the previous state packet
float    pcCmd         = 0;          // last accepted CMD_ACCEL (clipped), rad/s^2
bool     pcSeen        = false;      // any valid frame since boot
uint32_t pcLastRxMs    = 0;          // millis() of the last valid frame (watchdog + text gate)

// ======================= helpers =======================
float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
float wrapPi(float x) { return atan2f(sinf(x), cosf(x)); }
float armAngle() { return (float)(stepPos - armZero) * TWO_PI / STEPS_PER_REV; }
float psiMeasured() { return encSign * (float)(readEncoder() - encZero) * TWO_PI / ENC_CPR; }

// PC: text output is allowed unless a binary frame arrived within the last PC_QUIET_MS
bool textAllowed() { return !(pcSeen && (uint32_t)(millis() - pcLastRxMs) < PC_QUIET_MS); }
#define TEXT_PRINTF(...)  do { if (textAllowed()) Serial.printf(__VA_ARGS__); } while (0)
#define TEXT_PRINTLN(...) do { if (textAllowed()) Serial.println(__VA_ARGS__); } while (0)

void setDriver(bool on) {
  armVel = 0;
  setArmVelocity(0);
  digitalWrite(EN_PIN, on ? LOW : HIGH);
  driverEnabled = on;
  if (on) armZero = stepPos;            // where the arm is now becomes the centre
  mode = IDLE;
  digitalWrite(LED_PIN, LOW);
  TEXT_PRINTLN(on ? "Driver ENABLED (current arm position = centre)"
                  : "Driver DISABLED - arm is free");
}

void computeGains() {
  // Plant near upright:  arm'' = u ,  alpha'' = a*alpha + b*u   (u = arm acceleration)
  // u = K1*arm + K2*arm' + K3*alpha + K4*alpha'  -> place the 4 closed-loop poles
  float c[5] = {1, 0, 0, 0, 0};
  for (int k = 0; k < 4; k++)
    for (int i = 4; i >= 1; i--) c[i] -= POLES[k] * c[i - 1];
  float a = pendA, b = pendB;
  K1 = c[4] / a;
  K2 = c[3] / a;
  K4 = -(c[1] + K2) / b;
  K3 = -(c[2] + a + K1) / b;
}

void resetObserver() {
  obsPsi = psiMeasured();
  obsPsiD = 0;
  lastU = 0;
}

void observerUpdate(float psiM, float u) {
  // predict with the pendulum model, then correct with the encoder reading
  obsPsi  += obsPsiD * CTRL_DT;
  obsPsiD += (-pendA * sinf(obsPsi) - pendB * cosf(obsPsi) * u) * CTRL_DT;
  float e = psiM - obsPsi;
  obsPsi  += 2.0f * 0.8f * OBS_W * CTRL_DT * e;
  obsPsiD += OBS_W * OBS_W * CTRL_DT * e;
}

// ======================= calibration (blocking) =======================
bool waitStill(uint32_t stillMs, uint32_t timeoutMs) {
  long ref = readEncoder();
  uint32_t t0 = millis(), tStill = millis();
  while (millis() - t0 < timeoutMs) {
    long c = readEncoder();
    if (labs(c - ref) > 1) { ref = c; tStill = millis(); }
    if (millis() - tStill >= stillMs) return true;
    delay(5);
  }
  return false;
}

void blockingAccel(float accel, uint32_t ms) {
  for (uint32_t i = 0; i < ms; i++) {
    armVel = clampf(armVel + accel * 0.001f, -V_MAX, V_MAX);
    setArmVelocity(armVel);
    delayMicroseconds(1000);
  }
}

void blockingHome(uint32_t timeoutMs) {
  uint32_t t0 = millis();
  while (millis() - t0 < timeoutMs) {
    float th = armAngle();
    if (fabsf(th) < 0.005f && fabsf(armVel) < 0.05f) break;
    float u = clampf(-8.0f * th - 5.0f * armVel, -30.0f, 30.0f);
    armVel = clampf(armVel + u * 0.001f, -3.0f, 3.0f);
    setArmVelocity(armVel);
    delayMicroseconds(1000);
  }
  armVel = 0;
  setArmVelocity(0);
}

// Period of the free swing, from rising zero crossings (seconds, 0 if not enough swings)
float measurePeriod(uint32_t windowMs) {
  const long H = 3;                         // counts, noise margin
  bool armed = false;
  int n = 0;
  uint32_t tFirst = 0, tLast = 0, t0 = millis();
  while (millis() - t0 < windowMs) {
    long d = readEncoder() - encZero;
    if (d < -H) armed = true;
    else if (armed && d >= 0) {
      uint32_t now = micros();
      if (n == 0) tFirst = now;
      tLast = now;
      n++;
      armed = false;
    }
    delayMicroseconds(100);
  }
  if (n < 3) return 0;
  return (tLast - tFirst) * 1e-6f / (n - 1);
}

bool calibrate() {
  mode = IDLE;
  if (!driverEnabled) setDriver(true);
  TEXT_PRINTLN();
  TEXT_PRINTLN("=== Calibration: let the stick hang down and keep your hands off ===");
  blockingHome(5000);
  if (!waitStill(1500, 20000)) {
    TEXT_PRINTLN("Calibration FAILED: the stick never stopped moving.");
    return false;
  }
  encZero = readEncoder();

  // 1) Direction: accelerate the arm forward; the hanging stick lags behind (moves backward)
  long c0 = readEncoder();
  blockingAccel(200.0f, 50);
  long delta = readEncoder() - c0;
  blockingAccel(-200.0f, 50);
  armVel = 0;
  setArmVelocity(0);
  TEXT_PRINTF("Kick test: encoder moved %ld counts\n", delta);
  if (labs(delta) < 8) {
    TEXT_PRINTLN("Calibration FAILED: encoder barely moved. Check motor (does it turn?) and encoder wiring.");
    return false;
  }
  encSign = (delta < 0) ? 1 : -1;
  // PC: the compile-time sign is what PC mode uses after every reboot
  if (encSign != ENC_SIGN) {
    TEXT_PRINTF("!! WARNING: measured encoder sign %d differs from compile-time ENC_SIGN = %d.\n"
                "!! Using %d until reboot. Set ENC_SIGN = %d in FurutaRL.ino and re-flash before PC runs.\n",
                encSign, ENC_SIGN, encSign, encSign);
  }

  // 2) Natural swing period -> pendulum constant a = (2*pi/T)^2
  float period = measurePeriod(3000);
  if (PEND_A_OVERRIDE > 0) {
    pendA = PEND_A_OVERRIDE;
    TEXT_PRINTF("Using PEND_A_OVERRIDE a = %.1f\n", pendA);
  } else if (period > 0.2f && period < 1.5f) {
    pendA = sq(TWO_PI / period);
    TEXT_PRINTF("Swing period %.3f s  ->  a = %.1f 1/s^2\n", period, pendA);
  } else {
    pendA = PEND_A;
    TEXT_PRINTF("Could not measure swing period (stick stops too fast?) - using PEND_A = %.0f\n", pendA);
  }
  pendB = ARM_RADIUS * pendA / GRAVITY;
  computeGains();

  // 3) Back to centre, settle, re-zero the hanging position
  blockingHome(5000);
  waitStill(1500, 20000);
  encZero = readEncoder();
  resetObserver();

  TEXT_PRINTF("Encoder sign %d | a=%.1f b=%.3f | gains K1=%.1f K2=%.1f K3=%.1f K4=%.1f\n",
              encSign, pendA, pendB, K1, K2, K3, K4);
  TEXT_PRINTF("For PC mode (survives reboots): set ENC_SIGN = %d and PEND_A = %.1f in FurutaRL.ino "
              "(now: %d, %.1f)\n", encSign, pendA, ENC_SIGN, PEND_A);
  TEXT_PRINTLN("Calibration done.");
  calibrated = true;
  return true;
}

// ======================= PC mode (binary protocol) =======================
// Acceleration that brings v to rest at |accel| <= decel (same formula as the user's STOPPING).
float brakeAccel(float v, float decel) {
  if (v == 0.0f) return 0.0f;
  return -copysignf(fminf(decel, fabsf(v) / CTRL_DT), v);
}

void pcLed() {
  uint32_t ms = millis();
  bool on;
  if (pcLatched & (FLAG_ESTOP | FLAG_ARM_LIMIT)) on = (ms / 100) & 1;
  else if (pcLatched & FLAG_BOOT) on = (ms / 500) & 1;
  else on = true;
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

// 1 kHz step in mode PC. Same structure as sim_transport.py SimTransport._substep().
void pcStep() {
  float th = armAngle();
  observerUpdate(psiMeasured(), lastU);   // always run, so alpha stays valid in BOOT / ESTOP

  if (!driverEnabled) {                   // BOOT or ESTOP: no stepping at all
    armVel = 0;
    lastU = 0;
    setArmVelocity(0);
    pcOmegaSat = false;
    pcLed();
    return;
  }

  const bool locked = (pcLatched & (FLAG_BOOT | FLAG_ESTOP)) != 0;
  if (!locked && (uint32_t)(millis() - pcLastRxMs) > WATCHDOG_MS) pcWatchdog = true;

  const float lim = (pcLatched & FLAG_ARM_LIMIT) ? RECOVERY_OMEGA : OMEGA_MAX;
  const bool beyond = fabsf(th) >= THETA_LIMIT;
  float u;
  if (locked) {                                        // driver on but not armed: brake to rest
    u = brakeAccel(armVel, FAULT_DECEL);
  } else if (beyond && armVel * th > 0.0f) {           // moving outward past the arm limit
    pcLatched |= FLAG_ARM_LIMIT;
    u = brakeAccel(armVel, FAULT_DECEL);
  } else if (pcWatchdog || pcStop) {
    u = brakeAccel(armVel, A_MAX);
  } else if ((pcLatched & FLAG_ARM_LIMIT) || beyond) { // recovery: slow, never further outward
    float w = clampf(armVel + pcCmd * CTRL_DT, -lim, lim);
    if (beyond && w * th > 0.0f) w = 0.0f;
    u = clampf((w - armVel) / CTRL_DT, -FAULT_DECEL, FAULT_DECEL);
  } else {
    u = pcCmd;                                         // already clipped to +/-A_MAX
  }

  // same integration as the user's controlStep()
  float vNew = clampf(armVel + u * CTRL_DT, -OMEGA_MAX, OMEGA_MAX);
  if (fabsf(vNew) < 1e-6f) vNew = 0.0f;                // brake residue
  lastU = (vNew - armVel) / CTRL_DT;                   // actually applied acceleration -> observer
  armVel = vNew;
  setArmVelocity(armVel);
  pcOmegaSat = fabsf(armVel) >= lim - 1e-4f;
  pcLed();
}

uint16_t crc16Update(uint16_t crc, uint8_t b) {
  crc ^= (uint16_t)b << 8;
  for (uint8_t i = 0; i < 8; i++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  return crc;
}

int expectedPayloadLen(uint8_t type) {
  switch (type) {
    case CMD_ACCEL: return 4;
    case CMD_RESET: return 1;
    case CMD_ESTOP:
    case CMD_PING:
    case CMD_STOP:  return 0;
    default:        return -1;               // unknown (MSG_STATE is never accepted by the MCU)
  }
}

void sendState(uint8_t seq) {
  const uint32_t tUs = micros();
  const float theta = armAngle();
  float alpha = wrapPi((float)PI + ALPHA_SIGN * obsPsi);
  if (alpha <= -(float)PI) alpha = (float)PI;  // protocol range (-pi, pi]
  const float thetaDot = armVel;
  const float alphaDot = ALPHA_SIGN * obsPsiD;
  uint8_t flags = pcLatched;
  if (pcWatchdog)  flags |= FLAG_WATCHDOG;
  if (pcStop)      flags |= FLAG_STOP;
  if (pcOmegaSat)  flags |= FLAG_OMEGA_SAT;
  if (pcAccelClip) flags |= FLAG_ACCEL_CLIP;
  if (pcRxError)   flags |= FLAG_RX_ERROR;
  pcRxError = false;

  uint8_t f[5 + STATE_LEN + 2];
  f[0] = SYNC1;
  f[1] = SYNC2;
  f[2] = MSG_STATE;
  f[3] = seq;
  f[4] = STATE_LEN;
  memcpy(&f[5], &tUs, 4);                      // ESP32: little-endian, IEEE-754 float
  memcpy(&f[9], &theta, 4);
  memcpy(&f[13], &alpha, 4);
  memcpy(&f[17], &thetaDot, 4);
  memcpy(&f[21], &alphaDot, 4);
  f[25] = flags;
  uint16_t crc = 0xFFFF;
  for (uint8_t i = 2; i < 26; i++) crc = crc16Update(crc, f[i]);
  f[26] = (uint8_t)(crc & 0xFF);
  f[27] = (uint8_t)(crc >> 8);
  Serial.write(f, sizeof(f));
}

// A valid frame takes control from the user's controller.
void enterPcMode() {
  if (mode == PC_CTRL) return;
  if (!driverEnabled) resetObserver();         // the observer is not run while the driver is off
  if (armVel != 0.0f) pcStop = true;           // arm was moving (swing-up/balance/homing): brake to rest
  pcCmd = 0;
  mode = PC_CTRL;
  digitalWrite(LED_PIN, LOW);
}

// CMD_RESET: zero the arm angle here, stop at once, clear latched faults, enable the driver.
void pcReset(uint8_t options) {
  if (!driverEnabled) setDriver(true);         // (also sets armZero and mode = IDLE)
  armVel = 0;
  setArmVelocity(0);
  lastU = 0;
  armZero = stepPos;
  if (options & RESET_REZERO_ENCODER) {        // the current pendulum angle becomes "hanging" (alpha = pi)
    long c = readEncoder();
    float dPsi = encSign * (float)(c - encZero) * TWO_PI / ENC_CPR;
    encZero = c;
    obsPsi -= dPsi;                            // shift the observer with the zero (keeps obsPsiD)
  }
  pcLatched = 0;
  pcCmd = 0;
  pcWatchdog = pcStop = pcAccelClip = pcOmegaSat = false;
  mode = PC_CTRL;
}

// CMD_ESTOP: stop stepping at once, disable the driver (arm free), latch.
void pcEstop() {
  pcLatched |= FLAG_ESTOP;
  pcCmd = 0;
  setDriver(false);                            // armVel = 0, step rate 0, EN high
  lastU = 0;
  mode = PC_CTRL;
}

void handleFrame(uint8_t type, uint8_t seq, const uint8_t *payload) {
  pcSeen = true;
  pcLastRxMs = millis();                       // before anything prints: text is now suppressed
  enterPcMode();
  switch (type) {
    case CMD_ACCEL: {
      if (pcLatched & (FLAG_BOOT | FLAG_ESTOP)) break;   // not armed / E-stopped: ignored
      uint32_t bits;
      memcpy(&bits, payload, 4);
      if ((bits & 0x7F800000UL) == 0x7F800000UL) {       // NaN or inf
        pcRxError = true;
        break;
      }
      float a;
      memcpy(&a, payload, 4);
      pcAccelClip = fabsf(a) > A_MAX;
      pcCmd = clampf(a, -A_MAX, A_MAX);
      pcWatchdog = false;
      pcStop = false;
      break;
    }
    case CMD_RESET: pcReset(payload[0]); break;
    case CMD_ESTOP: pcEstop(); break;
    case CMD_STOP:  pcStop = true; break;
    case CMD_PING:
    default: break;
  }
  sendState(seq);
}

// Byte-wise frame parser: A5 5A type seq len payload[len] crcLo crcHi
const uint8_t RX_SYNC1 = 0, RX_SYNC2 = 1, RX_TYPE = 2, RX_SEQ = 3, RX_LEN = 4, RX_PAYLOAD = 5,
              RX_CRC_LO = 6, RX_CRC_HI = 7;
uint8_t  rxState = RX_SYNC1;
uint8_t  rxType, rxSeq, rxLen, rxIdx, rxCrcLo;
uint8_t  rxBuf[MAX_PAYLOAD];
uint16_t rxCrc;
uint32_t rxStartMs;
uint8_t  textLineLen = 0;     // text line state: 0, 1 (one command letter), 2 (= invalid line)

void rxError() {
  pcRxError = true;
  rxState = RX_SYNC1;
  textLineLen = 2;            // the rest of a broken frame must never form a text command
}

void parseByte(uint8_t b) {
  switch (rxState) {
    case RX_SYNC1:
      if (b == SYNC1) { rxState = RX_SYNC2; rxStartMs = millis(); }
      break;
    case RX_SYNC2:
      if (b == SYNC2) rxState = RX_TYPE;
      else if (b != SYNC1) { rxState = RX_SYNC1; textLineLen = 2; }
      break;
    case RX_TYPE:
      rxType = b;
      rxCrc = crc16Update(0xFFFF, b);
      rxState = RX_SEQ;
      break;
    case RX_SEQ:
      rxSeq = b;
      rxCrc = crc16Update(rxCrc, b);
      rxState = RX_LEN;
      break;
    case RX_LEN: {
      int expect = expectedPayloadLen(rxType);
      if (expect < 0 || b != (uint8_t)expect || b > MAX_PAYLOAD) { rxError(); break; }
      rxLen = b;
      rxIdx = 0;
      rxCrc = crc16Update(rxCrc, b);
      rxState = (b == 0) ? RX_CRC_LO : RX_PAYLOAD;
      break;
    }
    case RX_PAYLOAD:
      rxBuf[rxIdx++] = b;
      rxCrc = crc16Update(rxCrc, b);
      if (rxIdx >= rxLen) rxState = RX_CRC_LO;
      break;
    case RX_CRC_LO:
      rxCrcLo = b;
      rxState = RX_CRC_HI;
      break;
    case RX_CRC_HI:
      rxState = RX_SYNC1;
      if ((uint16_t)(((uint16_t)b << 8) | rxCrcLo) == rxCrc) handleFrame(rxType, rxSeq, rxBuf);
      else rxError();
      break;
    default:
      rxState = RX_SYNC1;
      break;
  }
}

// ======================= control loop (1 kHz) =======================
void controlStep() {
  if (mode == PC_CTRL) { pcStep(); return; }       // PC: laptop in control
  if (!driverEnabled) return;

  float th = armAngle();
  observerUpdate(psiMeasured(), lastU);
  float alpha  = wrapPi(obsPsi - PI);                     // 0 = upright
  float energy = obsPsiD * obsPsiD / (2.0f * pendA) + 1.0f - cosf(obsPsi);   // 0 down, 2 up
  float catchRad = radians(CATCH_DEG), fallRad = radians(FALL_DEG);
  float vLimit = V_MAX;
  float u = 0;

  if ((mode == SWING || mode == BALANCE || mode == WAIT_CATCH) && fabsf(th) > radians(ARM_LIMIT_DEG)) {
    TEXT_PRINTLN("!! Arm limit reached - stopping (check cable / tune swing-up)");
    mode = STOPPING;
  }

  if (mode == BALANCE && fabsf(alpha) > fallRad) {
    TEXT_PRINTLN("Stick fell");
    mode = autoSwing ? SWING : WAIT_CATCH;
  }
  if ((mode == SWING || mode == WAIT_CATCH) && fabsf(alpha) < catchRad) {
    TEXT_PRINTLN("Caught - BALANCING");
    mode = BALANCE;
  }

  switch (mode) {
    case IDLE:
      armVel = 0;
      break;

    case STOPPING:
      u = -copysignf(fminf(U_MAX, fabsf(armVel) / CTRL_DT), armVel);
      if (fabsf(armVel) < 1e-3f) { armVel = 0; mode = HOMING; }
      break;

    case HOMING:
    case WAIT_CATCH:                                        // hold the arm at the centre
      vLimit = 3.0f;
      u = clampf(-8.0f * th - 5.0f * armVel, -30.0f, 30.0f);
      if (mode == HOMING && fabsf(th) < 0.005f && fabsf(armVel) < 0.05f) {
        armVel = 0; u = 0; mode = IDLE;
        TEXT_PRINTLN("Arm at centre - IDLE");
      }
      break;

    case SWING: {
      float s = -obsPsiD * cosf(obsPsi);                    // direction that adds energy
      if (energy < 0.02f && fabsf(obsPsiD) < 0.3f) {
        u = swingAccel;                                     // kick to get it moving
      } else {
        u = fminf(swingAccel, swingAccel * 3.0f * fmaxf(0.0f, energyTarget - energy));
        u = (s > 0) ? u : -u;
      }
      // Diagnostics: report how high each swing gets (the stick stops and turns back)
      static float prevPsiD = 0;
      static uint32_t lastPeakMs = 0;
      if ((prevPsiD > 0) != (obsPsiD > 0) && millis() - lastPeakMs > 100) {
        lastPeakMs = millis();
        TEXT_PRINTF("  swing peak %5.1f deg (180 = upright) | arm %6.1f deg | energy %.2f\n",
                    fabsf(degrees(wrapPi(obsPsi))), degrees(th), energy);
      }
      prevPsiD = obsPsiD;
      u += -SWING_KC * th - SWING_KCD * armVel;             // stay near the centre
      u = clampf(u, -1.5f * swingAccel, 1.5f * swingAccel);
      break;
    }

    case BALANCE:
      u = K1 * th + K2 * armVel + K3 * alpha + K4 * obsPsiD;
      break;

    default:
      break;
  }

  u = clampf(u, -U_MAX, U_MAX);
  float vNew = clampf(armVel + u * CTRL_DT, -vLimit, vLimit);
  lastU = (vNew - armVel) / CTRL_DT;
  armVel = vNew;
  setArmVelocity(armVel);
  digitalWrite(LED_PIN, mode == BALANCE ? HIGH : LOW);
}

// ======================= serial =======================
void printHelp() {
  TEXT_PRINTLN();
  TEXT_PRINTLN("Commands (ONE letter + Enter; Serial Monitor 921600 baud, line ending Newline):");
  TEXT_PRINTLN("  s = swing up + balance     b = balance only (lift stick by hand)");
  TEXT_PRINTLN("  x = stop + centre arm      c = calibrate (stick hanging still)");
  TEXT_PRINTLN("  + / - = swing-up strength  < / > = energy target    t = telemetry on/off");
  TEXT_PRINTLN("  d = disable driver         e = enable driver      h = help");
  TEXT_PRINTLN("PC mode: binary frames from the laptop take over; text is silent while they arrive.");
  TEXT_PRINTF("Swing-up strength: %.0f rad/s^2   Calibrated: %s   ENC_SIGN %d  PEND_A %.1f  ALPHA_SIGN %+.0f\n",
              swingAccel, calibrated ? "yes" : "no", ENC_SIGN, PEND_A, ALPHA_SIGN);
}

void handleTextCommand(char ch) {
  switch (ch) {
    case 's':
      if (!calibrated && !calibrate()) break;
      resetObserver();
      autoSwing = true;
      mode = SWING;
      TEXT_PRINTLN("SWING-UP started (x = stop)");
      break;
    case 'b':
      if (!calibrated && !calibrate()) break;
      resetObserver();
      autoSwing = false;
      mode = WAIT_CATCH;
      TEXT_PRINTF("Lift the stick slowly to upright - motor takes over within %.0f deg (x = stop)\n", CATCH_DEG);
      break;
    case 'x':
      if (driverEnabled && mode != IDLE) mode = STOPPING;
      TEXT_PRINTLN("Stopping");
      break;
    case 'c':
      calibrate();
      break;
    case '+':
      swingAccel = fminf(swingAccel + 25.0f, 300.0f);
      TEXT_PRINTF("Swing-up strength: %.0f\n", swingAccel);
      break;
    case '-':
      swingAccel = fmaxf(swingAccel - 25.0f, 50.0f);
      TEXT_PRINTF("Swing-up strength: %.0f\n", swingAccel);
      break;
    case '>':
      energyTarget = fminf(energyTarget + 0.1f, 3.0f);
      TEXT_PRINTF("Energy target: %.1f\n", energyTarget);
      break;
    case '<':
      energyTarget = fmaxf(energyTarget - 0.1f, 1.8f);
      TEXT_PRINTF("Energy target: %.1f\n", energyTarget);
      break;
    case 't':
      telemetry = !telemetry;
      TEXT_PRINTLN(telemetry ? "Telemetry ON" : "Telemetry OFF");
      break;
    case 'd':
      setDriver(false);
      pcLatched |= FLAG_ESTOP;                 // PC: driver off = E-stop for the PC (cleared by CMD_RESET)
      break;
    case 'e': setDriver(true);  break;
    case 'h': case '?': printHelp(); break;
    default: TEXT_PRINTF("Unknown command '%c' - type h\n", ch);
  }
}

// PC: a text command is one printable character followed by CR or LF. Ignored while the PC is
// active, and a line containing any non-printable byte is discarded.
void textByte(uint8_t b) {
  static char lineCmd = 0;
  if (!textAllowed()) { textLineLen = 0; return; }   // PC active: every non-frame byte is garbage
  if (b == '\n' || b == '\r') {
    if (textLineLen == 1) handleTextCommand(lineCmd);
    textLineLen = 0;
    return;
  }
  if (b == ' ' || b == '\t') return;
  if (b < 0x20 || b > 0x7E) { textLineLen = 2; return; }
  if (textLineLen == 0) lineCmd = (char)b;
  if (textLineLen < 2) textLineLen++;
}

// PC: byte dispatcher. 0xA5 (outside a frame) starts a binary frame, everything else is text.
void handleSerial() {
  if (rxState != RX_SYNC1 && (uint32_t)(millis() - rxStartMs) > RX_FRAME_TIMEOUT_MS) rxError();
  int n = Serial.available();
  while (n-- > 0) {
    int c = Serial.read();
    if (c < 0) break;
    uint8_t b = (uint8_t)c;
    if (rxState == RX_SYNC1 && b != SYNC1) textByte(b);
    else parseByte(b);
  }
}

void printTelemetry() {
  static uint32_t last = 0;
  uint32_t interval = (mode == IDLE || mode == PC_CTRL) ? 1000 : 100;
  if (!telemetry || !textAllowed() || millis() - last < interval) return;
  last = millis();
  float alphaDeg = degrees(wrapPi(obsPsi - PI));
  float energy = obsPsiD * obsPsiD / (2.0f * pendA) + 1.0f - cosf(obsPsi);
  Serial.printf("%-10s | stick %7.1f deg from upright | arm %7.1f deg | arm speed %6.2f rad/s | energy %4.2f/%.1f\n",
                MODE_NAMES[mode], alphaDeg, degrees(armAngle()), armVel, energy, energyTarget);
}

// ======================= Arduino =======================
void setup() {
  Serial.setTxBufferSize(2048);
  Serial.begin(SERIAL_BAUD);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);
  digitalWrite(DIR_PIN, HIGH);
  digitalWrite(EN_PIN, HIGH);                  // PC: driver stays DISABLED until CMD_RESET / e / s / b / c

  pinMode(ENC_A, INPUT_PULLUP);
  pinMode(ENC_B, INPUT_PULLUP);
  encState = (digitalRead(ENC_A) << 1) | digitalRead(ENC_B);
  attachInterrupt(digitalPinToInterrupt(ENC_A), onEncoderEdge, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B), onEncoderEdge, CHANGE);

  stepTimer = timerBegin(1000000);                         // 1 MHz timer clock
  timerAttachInterrupt(stepTimer, &onStepTimer);
  timerAlarm(stepTimer, 1000000 / STEP_TICK_HZ, true, 0);  // every 25 us

  computeGains();
  encZero = readEncoder();                     // pendulum hanging still at power-up = alpha pi
  resetObserver();
  pcLatched = FLAG_BOOT;
  pcLastRxMs = millis();
  delay(500);                                  // PC: shorter than the user's 1500 ms (PC waits 2 s after opening the port)
  TEXT_PRINTLN();
  TEXT_PRINTLN("=== Rotary inverted pendulum - FurutaRL (text commands + PC binary protocol) ===");
  TEXT_PRINTLN("Driver DISABLED (arm free). e = enable here as centre; the PC enables it with CMD_RESET.");
  printHelp();
  TEXT_PRINTLN("Let the stick hang still, then press s (swing up) or b (balance by hand).");
}

void loop() {
  static uint32_t nextCtl = micros();
  handleSerial();

  if ((int32_t)(micros() - nextCtl) >= 0) {
    nextCtl += CTRL_PERIOD_US;
    if ((int32_t)(micros() - nextCtl) > 5000) nextCtl = micros();   // fell far behind (calibration): resync
    controlStep();
  }
  printTelemetry();
}
