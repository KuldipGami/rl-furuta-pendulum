/*
 * furuta_controller.ino -- Furuta (rotary inverted) pendulum controller firmware
 * CS 5180 project. Portable Arduino C++: ESP32 (recommended), Arduino Mega 2560, Uno/Nano.
 *
 *   Arm:      NEMA 17 stepper through a STEP/DIR driver (A4988 / DRV8825 / TMC2209 standalone).
 *             The PC commands arm angular ACCELERATION; the firmware integrates it into a
 *             velocity (1 kHz velocity loop) and generates step pulses at that rate with a
 *             phase accumulator (DDS) run from a fixed-rate tick (hardware timer ISR on ESP32
 *             and AVR, micros() polling elsewhere). Arm angle = step count (open loop).
 *   Pendulum: quadrature encoder, interrupt-driven 4x decoding. The pendulum must HANG AT REST
 *             at power-up: that position reads alpha = pi (alpha = 0 is upright).
 *   Link:     binary request/reply protocol over USB serial, CRC-16/CCITT-FALSE. Every valid
 *             PC->MCU frame is answered with one MSG_STATE frame. Python side:
 *             furuta/hardware/protocol.py (keep the two in sync!). Spec: hardware/README.md.
 *
 * Safety (see hardware/README.md checklist):
 *   - boot: driver DISABLED, motion ignored until the first CMD_RESET (zeroes the arm where it is);
 *   - |accel| <= A_MAX, |omega| <= OMEGA_MAX;
 *   - software arm limit: beyond +/-THETA_LIMIT outward motion is braked at FAULT_DECEL and
 *     FLAG_ARM_LIMIT latches; while latched only slow motion (<= RECOVERY_OMEGA) is allowed;
 *   - watchdog: no valid frame for WATCHDOG_MS -> decelerate to rest at A_MAX;
 *   - CMD_ESTOP or the E-stop button: stop stepping at once, disable the driver, latch.
 *     The software E-stop is NOT a substitute for a physical power switch on the motor supply.
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>

// =====================================================================================
// ================================  CONFIG BLOCK  =====================================
// ==== Everything hardware-specific lives here. Mirror changes in                 ====
// ==== furuta/hardware/sim_transport.py (FirmwareConfig) and hardware/README.md.  ====
// =====================================================================================

// ---- Serial link --------------------------------------------------------------------
// ESP32: 921600 (CP2102/CH340 bridges handle it; native-USB boards ignore the value).
// AVR @16 MHz: 921600 has -3.5 % baud error -> use 115200 (default) or 500000/1000000 (0 %).
#if defined(ARDUINO_ARCH_ESP32)
#define SERIAL_BAUD 921600UL
#else
#define SERIAL_BAUD 115200UL
#endif

// ---- Pins ---------------------------------------------------------------------------
#if defined(ARDUINO_ARCH_ESP32)
// ESP32 DevKit (WROOM-32). Avoid strapping pins 0/2/5/12/15 for inputs and 34-39 (no pull-ups).
// ESP32 GPIOs are 3.3 V ONLY: level-shift / divide 5 V encoder outputs!
static const uint8_t PIN_STEP = 26;
static const uint8_t PIN_DIR = 27;
static const uint8_t PIN_EN = 25;
static const uint8_t PIN_ENC_A = 32;
static const uint8_t PIN_ENC_B = 33;
static const uint8_t PIN_ESTOP = 14;  // E-stop button to GND (normally-closed recommended, see README)
static const uint8_t PIN_LED = 2;
#elif defined(__AVR_ATmega2560__)
// Arduino Mega 2560: encoder on external-interrupt pins 2/3 (also usable: 18, 19, 20, 21).
static const uint8_t PIN_STEP = 8;
static const uint8_t PIN_DIR = 9;
static const uint8_t PIN_EN = 10;
static const uint8_t PIN_ENC_A = 2;
static const uint8_t PIN_ENC_B = 3;
static const uint8_t PIN_ESTOP = 7;
static const uint8_t PIN_LED = 13;
#else
// Arduino Uno / Nano (ATmega328P) and other boards: encoder MUST be on interrupt pins 2/3.
static const uint8_t PIN_STEP = 8;
static const uint8_t PIN_DIR = 9;
static const uint8_t PIN_EN = 10;
static const uint8_t PIN_ENC_A = 2;
static const uint8_t PIN_ENC_B = 3;
static const uint8_t PIN_ESTOP = 7;
static const uint8_t PIN_LED = 13;
#endif

// E-stop button: NC (normally closed) contact between PIN_ESTOP and GND. With USE_ESTOP_BUTTON 1
// and NOTHING wired, the pull-up reads HIGH and the board stays E-stopped: wire the button,
// jumper the pin to GND, or set USE_ESTOP_BUTTON 0.
#define USE_ESTOP_BUTTON 1  // 1: PIN_ESTOP with INPUT_PULLUP is monitored (0: ignore the pin)
#define ESTOP_TRIP_LEVEL HIGH  // level that trips: HIGH = NC button to GND (opens/broken wire -> trip)
#define EN_ACTIVE_LOW 1  // A4988/DRV8825/TMC2209: ENABLE is active LOW
#define ENC_USE_PULLUPS 1  // internal pull-ups on encoder lines (open-collector encoders)

// ---- Mechanics ----------------------------------------------------------------------
static constexpr float FULL_STEPS_PER_REV = 200.0f;  // NEMA 17, 1.8 deg/step
static constexpr float MICROSTEPS = 8.0f;  // MUST match the driver's MS1/MS2/MS3 jumpers
static constexpr float GEAR_RATIO = 1.0f;  // motor revolutions per arm revolution
static constexpr bool DIR_INVERT = false;  // flip if +accel turns the arm the wrong way
static constexpr long ENC_CPR = 2400;  // encoder counts per revolution AFTER 4x decoding (600 PPR)
static constexpr bool ENC_INVERT = false;  // flip to satisfy the sign convention (README)

// ---- Motion limits (keep consistent with furuta/sim/params.py) ----------------------
static constexpr float A_MAX = 50.0f;  // |arm acceleration| [rad/s^2]
static constexpr float OMEGA_MAX = 20.0f;  // |arm velocity| [rad/s] (check the motor torque curve)
static constexpr float THETA_LIMIT = 3.6f;  // software arm limit [rad] (env terminates at pi first)
static constexpr float FAULT_DECEL = 200.0f;  // braking at the arm limit [rad/s^2] (may skip steps)
static constexpr float RECOVERY_OMEGA = 2.0f;  // |omega| cap while FLAG_ARM_LIMIT is latched [rad/s]
static constexpr uint32_t WATCHDOG_MS = 100;  // no valid frame for this long -> decelerate to rest

// ---- Timing / estimation ------------------------------------------------------------
static constexpr uint32_t VEL_LOOP_HZ = 1000;  // velocity integration + alpha_dot estimator rate
static constexpr uint8_t VEL_WINDOW = 20;  // alpha_dot = finite difference over VEL_WINDOW ticks (20 ms)
static constexpr float ALPHA_DOT_LPF = 1.0f;  // extra 1st-order low-pass coefficient (1.0 = off)
static constexpr uint32_t RX_FRAME_TIMEOUT_MS = 20;  // drop a partial frame after this long
#if defined(ARDUINO_ARCH_ESP32)
static constexpr uint32_t STEP_TICK_HZ = 40000;  // step-generator tick (max step rate = TICK/2)
#elif defined(__AVR__)
static constexpr uint32_t STEP_TICK_HZ = 20000;
#else
static constexpr uint32_t STEP_TICK_HZ = 10000;  // micros()-polled fallback
#endif

// =====================================================================================
// ============================  END OF CONFIG BLOCK  ==================================
// =====================================================================================

static constexpr float kPi = 3.14159265358979f;
static constexpr float kTwoPi = 6.28318530717959f;
static constexpr float STEPS_PER_RAD = FULL_STEPS_PER_REV * MICROSTEPS * GEAR_RATIO / kTwoPi;
static constexpr float RAD_PER_STEP = 1.0f / STEPS_PER_RAD;
static constexpr float RAD_PER_COUNT = (ENC_INVERT ? -1.0f : 1.0f) * kTwoPi / (float)ENC_CPR;
static constexpr float PHASE_PER_STEP_RATE = 4294967296.0f / (float)STEP_TICK_HZ;  // 2^32 / tick
static constexpr uint32_t VEL_PERIOD_US = 1000000UL / VEL_LOOP_HZ;
static constexpr float VEL_DT = 1.0f / (float)VEL_LOOP_HZ;

static_assert(OMEGA_MAX * STEPS_PER_RAD < 0.5f * (float)STEP_TICK_HZ,
              "OMEGA_MAX needs more than STEP_TICK_HZ/2 steps/s: lower MICROSTEPS or raise STEP_TICK_HZ");
static_assert(VEL_WINDOW >= 1 && VEL_WINDOW < 64, "VEL_WINDOW out of range");
static_assert(FAULT_DECEL >= A_MAX, "FAULT_DECEL must be >= A_MAX");

// ---- Protocol constants (== furuta/hardware/protocol.py) ----------------------------
static const uint8_t SYNC1 = 0xA5, SYNC2 = 0x5A;
static const uint8_t CMD_ACCEL = 0x01, CMD_RESET = 0x02, CMD_ESTOP = 0x03, CMD_PING = 0x04,
                     CMD_STOP = 0x05, MSG_STATE = 0x81;
static const uint8_t RESET_REZERO_ENCODER = 0x01;
static const uint8_t FLAG_BOOT = 0x01, FLAG_ESTOP = 0x02, FLAG_ARM_LIMIT = 0x04,
                     FLAG_WATCHDOG = 0x08, FLAG_STOP = 0x10, FLAG_OMEGA_SAT = 0x20,
                     FLAG_ACCEL_CLIP = 0x40, FLAG_RX_ERROR = 0x80;
static const uint8_t MAX_PAYLOAD = 32;
static const uint8_t STATE_PAYLOAD_LEN = 21;  // uint32 t_us, 4 x float32, uint8 flags

// ---- Portability helpers ------------------------------------------------------------
#if defined(ARDUINO_ARCH_ESP32)
#define FAST_ISR IRAM_ATTR
static portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
// All ISRs are attached from setup(), i.e. on the same core as loop(), so a
// task-level critical section (interrupts off on this core) excludes them.
#define CRIT_BEGIN() portENTER_CRITICAL(&g_mux)
#define CRIT_END() portEXIT_CRITICAL(&g_mux)
#else
#define FAST_ISR
#define CRIT_BEGIN() noInterrupts()
#define CRIT_END() interrupts()
#endif

#if defined(__AVR__)
// Direct port access in ISRs (digitalRead/digitalWrite cost ~4 us each on AVR).
static volatile uint8_t *g_stepOut, *g_dirOut, *g_encAIn, *g_encBIn;
static uint8_t g_stepMask, g_dirMask, g_encAMask, g_encBMask;
static inline void stepPinWrite(bool v) { if (v) *g_stepOut |= g_stepMask; else *g_stepOut &= (uint8_t)~g_stepMask; }
static inline void dirPinWrite(bool v) { if (v) *g_dirOut |= g_dirMask; else *g_dirOut &= (uint8_t)~g_dirMask; }
static inline uint8_t encRead() {
  return (uint8_t)((((*g_encAIn & g_encAMask) != 0) << 1) | ((*g_encBIn & g_encBMask) != 0));
}
#else
static inline void stepPinWrite(bool v) { digitalWrite(PIN_STEP, v ? HIGH : LOW); }
static inline void dirPinWrite(bool v) { digitalWrite(PIN_DIR, v ? HIGH : LOW); }
static inline uint8_t encRead() {
  return (uint8_t)(((digitalRead(PIN_ENC_A) == HIGH) << 1) | (digitalRead(PIN_ENC_B) == HIGH));
}
#endif

// ---- Shared state (ISR <-> loop) ----------------------------------------------------
static volatile int32_t g_stepCount = 0;  // arm position in (micro)steps, + = positive theta
static volatile uint32_t g_phaseInc = 0;  // DDS increment per tick (|step rate| * 2^32 / tick)
static volatile uint32_t g_phase = 0;
static volatile bool g_dirReq = true;  // requested direction (true = +theta)
static volatile bool g_driverOn = false;
static bool g_dirPin = true;  // ISR-only: direction currently on the DIR pin
static bool g_stepHigh = false;  // ISR-only
static volatile int32_t g_encCount = 0;  // pendulum encoder count (0 = hanging at boot)
static volatile uint8_t g_encPrev = 0;

// ---- Loop-only state ----------------------------------------------------------------
static float g_omega = 0.0f;  // arm velocity [rad/s] (what the step generator runs at)
static float g_cmdAccel = 0.0f;  // last accepted CMD_ACCEL, clipped [rad/s^2]
static float g_alphaDot = 0.0f;
static uint8_t g_latched = FLAG_BOOT;  // BOOT / ESTOP / ARM_LIMIT
static bool g_watchdog = false, g_stopReq = false, g_omegaSat = false, g_accelClip = false;
static bool g_rxErrorPending = false;
static uint32_t g_lastRxMs = 0;
static int32_t g_encRing[VEL_WINDOW + 1];
static uint8_t g_ringIdx = 0;

// =====================================================================================
// Interrupt service routines (no floating point in ISRs: unsafe on ESP32)
// =====================================================================================

// Step generator tick: DDS phase accumulator, one STEP pulse per overflow.
// The pulse lasts one tick (25-100 us >> driver minimum of 1-2 us). A DIR change
// is written one tick before the next step (setup time >> 650 ns DRV8825 spec).
// Because g_phaseInc < 2^31 (static_assert), overflows never occur on consecutive ticks.
void FAST_ISR stepTick() {
  if (g_stepHigh) {
    stepPinWrite(false);
    g_stepHigh = false;
  }
  if (!g_driverOn) return;
  const bool dir = g_dirReq;
  if (dir != g_dirPin) {
    dirPinWrite(dir != DIR_INVERT);
    g_dirPin = dir;
    return;
  }
  const uint32_t prev = g_phase;
  const uint32_t next = prev + g_phaseInc;
  g_phase = next;
  if (next < prev) {  // overflow -> step
    stepPinWrite(true);
    g_stepHigh = true;
    g_stepCount += g_dirPin ? 1 : -1;
  }
}

// 4x quadrature decoding: index = (previous AB << 2) | current AB.
// Gray sequence 00 -> 01 -> 11 -> 10 -> 00 counts +1 per edge. Invalid double
// transitions (missed edge) count 0.
static const int8_t QDEC[16] = {0, +1, -1, 0, -1, 0, 0, +1, +1, 0, 0, -1, 0, -1, +1, 0};

void FAST_ISR encoderISR() {
  const uint8_t s = encRead();
  g_encCount += QDEC[(g_encPrev << 2) | s];
  g_encPrev = s;
}

#if defined(ARDUINO_ARCH_ESP32)
static hw_timer_t *g_stepTimer = nullptr;
void FAST_ISR onStepTimer() { stepTick(); }
#elif defined(__AVR__)
ISR(TIMER1_COMPA_vect) { stepTick(); }
#endif

static void startStepTimer() {
#if defined(ARDUINO_ARCH_ESP32)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  g_stepTimer = timerBegin(1000000);  // 1 MHz timer clock
  timerAttachInterrupt(g_stepTimer, &onStepTimer);
  timerAlarm(g_stepTimer, 1000000UL / STEP_TICK_HZ, true, 0);
#else  // arduino-esp32 core 1.x / 2.x
  g_stepTimer = timerBegin(0, 80, true);  // 80 MHz APB / 80 = 1 MHz
  timerAttachInterrupt(g_stepTimer, &onStepTimer, true);
  timerAlarmWrite(g_stepTimer, 1000000UL / STEP_TICK_HZ, true);
  timerAlarmEnable(g_stepTimer);
#endif
#elif defined(__AVR__)
  // Timer1, CTC mode, prescaler 8 (F_CPU = 16 MHz -> 2 MHz timer clock). Disables Servo lib
  // and PWM on pins 9/10 (we use them as plain digital outputs).
  noInterrupts();
  TCCR1A = 0;
  TCCR1B = 0;
  TCNT1 = 0;
  OCR1A = (uint16_t)(F_CPU / 8UL / STEP_TICK_HZ - 1UL);
  TCCR1B |= (1 << WGM12) | (1 << CS11);
  TIMSK1 |= (1 << OCIE1A);
  interrupts();
#else
  // generic boards: stepTick() is polled from loop() (see pollStepTick)
#endif
}

#if !defined(ARDUINO_ARCH_ESP32) && !defined(__AVR__)
static void pollStepTick() {
  static uint32_t next = 0;
  static const uint32_t TICK_US = 1000000UL / STEP_TICK_HZ;
  const uint32_t now = micros();
  if ((int32_t)(now - next) < 0) return;
  noInterrupts();
  stepTick();
  interrupts();
  next += TICK_US;
  if ((int32_t)(now - next) > (int32_t)(4 * TICK_US)) next = now + TICK_US;  // fell behind: resync
}
#endif

// =====================================================================================
// Actuation helpers
// =====================================================================================
static void driverEnable(bool on) {
  digitalWrite(PIN_EN, (on != (bool)EN_ACTIVE_LOW) ? HIGH : LOW);
  g_driverOn = on;
}

static void applyStepRate(float omega) {
  const uint32_t inc = (uint32_t)(fabsf(omega) * STEPS_PER_RAD * PHASE_PER_STEP_RATE);
  CRIT_BEGIN();
  g_phaseInc = inc;
  g_dirReq = (omega >= 0.0f);
  CRIT_END();
}

static void hardStop() {
  g_omega = 0.0f;
  g_cmdAccel = 0.0f;
  applyStepRate(0.0f);
}

static void latchEstop() {
  g_latched |= FLAG_ESTOP;
  hardStop();
  driverEnable(false);  // arm free-wheels: open-loop theta is invalid until re-homed
}

static void resetEncoderRing(int32_t c) {
  for (uint8_t i = 0; i <= VEL_WINDOW; i++) g_encRing[i] = c;
  g_ringIdx = 0;
  g_alphaDot = 0.0f;
}

static void doReset(uint8_t options) {
  hardStop();
  CRIT_BEGIN();
  g_stepCount = 0;
  g_phase = 0;
  if (options & RESET_REZERO_ENCODER) g_encCount = 0;
  const int32_t enc = g_encCount;
  CRIT_END();
  if (options & RESET_REZERO_ENCODER) resetEncoderRing(enc);
  g_latched = 0;
  g_watchdog = g_stopReq = g_accelClip = g_omegaSat = false;
  driverEnable(true);
}

static inline float moveToward(float x, float target, float maxDelta) {
  if (x < target - maxDelta) return x + maxDelta;
  if (x > target + maxDelta) return x - maxDelta;
  return target;
}

static inline bool estopButtonTripped() {
#if USE_ESTOP_BUTTON
  return digitalRead(PIN_ESTOP) == ESTOP_TRIP_LEVEL;
#else
  return false;
#endif
}

// =====================================================================================
// 1 kHz velocity loop: integrate the commanded acceleration, enforce limits,
// update the step rate, estimate alpha_dot.
// =====================================================================================
static void velocityLoop() {
  int32_t steps, enc;
  CRIT_BEGIN();
  steps = g_stepCount;
  enc = g_encCount;
  CRIT_END();
  const float theta = (float)steps * RAD_PER_STEP;

  // alpha_dot: finite difference over VEL_WINDOW ticks (boxcar filter, delay VEL_WINDOW/2 ms)
  g_encRing[g_ringIdx] = enc;
  g_ringIdx = (uint8_t)((g_ringIdx + 1) % (VEL_WINDOW + 1));
  const int32_t oldest = g_encRing[g_ringIdx];
  const float raw = (float)(enc - oldest) * RAD_PER_COUNT * ((float)VEL_LOOP_HZ / (float)VEL_WINDOW);
  g_alphaDot += ALPHA_DOT_LPF * (raw - g_alphaDot);

  if (estopButtonTripped() && !(g_latched & FLAG_ESTOP)) latchEstop();
  if (!(g_latched & (FLAG_BOOT | FLAG_ESTOP)) && (uint32_t)(millis() - g_lastRxMs) > WATCHDOG_MS)
    g_watchdog = true;

  const float lim = (g_latched & FLAG_ARM_LIMIT) ? RECOVERY_OMEGA : OMEGA_MAX;
  float w = g_omega;
  if (g_latched & (FLAG_BOOT | FLAG_ESTOP)) {
    w = 0.0f;  // driver disabled anyway
  } else if (fabsf(theta) >= THETA_LIMIT && w * theta > 0.0f) {
    g_latched |= FLAG_ARM_LIMIT;  // moving outward beyond the limit: brake hard
    w = moveToward(w, 0.0f, FAULT_DECEL * VEL_DT);
  } else if (g_watchdog || g_stopReq) {
    w = moveToward(w, 0.0f, A_MAX * VEL_DT);
  } else {
    float target = w + g_cmdAccel * VEL_DT;
    if (target > lim) target = lim;
    if (target < -lim) target = -lim;
    if (fabsf(theta) >= THETA_LIMIT && target * theta > 0.0f) target = 0.0f;  // no creeping outward
    w = moveToward(w, target, FAULT_DECEL * VEL_DT);  // only binds when |w| > lim (recovery)
  }
  g_omega = w;
  g_omegaSat = fabsf(w) >= lim - 1e-4f;
  applyStepRate(w);
}

// =====================================================================================
// Serial protocol
// =====================================================================================
static uint16_t crc16Update(uint16_t crc, uint8_t b) {
  crc ^= (uint16_t)b << 8;
  for (uint8_t i = 0; i < 8; i++) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  return crc;
}

static int expectedPayloadLen(uint8_t type) {
  switch (type) {
    case CMD_ACCEL: return 4;
    case CMD_RESET: return 1;
    case CMD_ESTOP:
    case CMD_PING:
    case CMD_STOP: return 0;
    default: return -1;  // unknown (MSG_STATE is never accepted by the MCU)
  }
}

static float wrapPi(float a) {
  while (a >= kPi) a -= kTwoPi;
  while (a < -kPi) a += kTwoPi;
  return a;
}

static void sendState(uint8_t seq) {
  int32_t steps, enc;
  CRIT_BEGIN();
  steps = g_stepCount;
  enc = g_encCount;
  CRIT_END();
  const uint32_t tUs = micros();
  const float theta = (float)steps * RAD_PER_STEP;
  const float alpha = wrapPi(kPi + (float)(enc % ENC_CPR) * RAD_PER_COUNT);
  const float thetaDot = g_omega;
  const float alphaDot = g_alphaDot;
  uint8_t flags = g_latched;
  if (g_watchdog) flags |= FLAG_WATCHDOG;
  if (g_stopReq) flags |= FLAG_STOP;
  if (g_omegaSat) flags |= FLAG_OMEGA_SAT;
  if (g_accelClip) flags |= FLAG_ACCEL_CLIP;
  if (g_rxErrorPending) flags |= FLAG_RX_ERROR;
  g_rxErrorPending = false;

  uint8_t f[5 + STATE_PAYLOAD_LEN + 2];
  f[0] = SYNC1;
  f[1] = SYNC2;
  f[2] = MSG_STATE;
  f[3] = seq;
  f[4] = STATE_PAYLOAD_LEN;
  memcpy(&f[5], &tUs, 4);  // both AVR and ESP32 are little-endian, IEEE-754 float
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

static void handleFrame(uint8_t type, uint8_t seq, const uint8_t *payload) {
  g_lastRxMs = millis();
  switch (type) {
    case CMD_ACCEL:
      if (!(g_latched & (FLAG_BOOT | FLAG_ESTOP))) {
        float a;
        memcpy(&a, payload, 4);
        if (isfinite(a)) {
          g_accelClip = fabsf(a) > A_MAX;
          g_cmdAccel = a > A_MAX ? A_MAX : (a < -A_MAX ? -A_MAX : a);
          g_watchdog = false;
          g_stopReq = false;
        } else {
          g_rxErrorPending = true;
        }
      }
      break;
    case CMD_RESET: doReset(payload[0]); break;
    case CMD_ESTOP: latchEstop(); break;
    case CMD_STOP: g_stopReq = true; break;
    case CMD_PING:
    default: break;
  }
  sendState(seq);
}

// Byte-wise frame parser: A5 5A type seq len payload[len] crcLo crcHi
enum RxState : uint8_t { RX_SYNC1, RX_SYNC2, RX_TYPE, RX_SEQ, RX_LEN, RX_PAYLOAD, RX_CRC_LO, RX_CRC_HI };
static RxState g_rx = RX_SYNC1;
static uint8_t g_rxType, g_rxSeq, g_rxLen, g_rxIdx, g_rxCrcLo;
static uint8_t g_rxBuf[MAX_PAYLOAD];
static uint16_t g_rxCrc;
static uint32_t g_rxStartMs;

static void rxError() {
  g_rxErrorPending = true;
  g_rx = RX_SYNC1;
}

static void parseByte(uint8_t b) {
  switch (g_rx) {
    case RX_SYNC1:
      if (b == SYNC1) { g_rx = RX_SYNC2; g_rxStartMs = millis(); }
      break;
    case RX_SYNC2:
      if (b == SYNC2) g_rx = RX_TYPE;
      else if (b != SYNC1) g_rx = RX_SYNC1;
      break;
    case RX_TYPE:
      g_rxType = b;
      g_rxCrc = crc16Update(0xFFFF, b);
      g_rx = RX_SEQ;
      break;
    case RX_SEQ:
      g_rxSeq = b;
      g_rxCrc = crc16Update(g_rxCrc, b);
      g_rx = RX_LEN;
      break;
    case RX_LEN: {
      const int expect = expectedPayloadLen(g_rxType);
      if (expect < 0 || b != (uint8_t)expect || b > MAX_PAYLOAD) { rxError(); break; }
      g_rxLen = b;
      g_rxIdx = 0;
      g_rxCrc = crc16Update(g_rxCrc, b);
      g_rx = (b == 0) ? RX_CRC_LO : RX_PAYLOAD;
      break;
    }
    case RX_PAYLOAD:
      g_rxBuf[g_rxIdx++] = b;
      g_rxCrc = crc16Update(g_rxCrc, b);
      if (g_rxIdx >= g_rxLen) g_rx = RX_CRC_LO;
      break;
    case RX_CRC_LO:
      g_rxCrcLo = b;
      g_rx = RX_CRC_HI;
      break;
    case RX_CRC_HI:
      g_rx = RX_SYNC1;
      if ((uint16_t)(((uint16_t)b << 8) | g_rxCrcLo) == g_rxCrc) handleFrame(g_rxType, g_rxSeq, g_rxBuf);
      else rxError();
      break;
  }
}

static void serviceSerial() {
  if (g_rx != RX_SYNC1 && (uint32_t)(millis() - g_rxStartMs) > RX_FRAME_TIMEOUT_MS) rxError();
  int n = Serial.available();
  while (n-- > 0) parseByte((uint8_t)Serial.read());
}

// =====================================================================================
// Status LED: slow blink = BOOT (not armed), fast blink = ESTOP / ARM_LIMIT, on = armed
// =====================================================================================
static void serviceLed() {
  const uint32_t ms = millis();
  bool on;
  if (g_latched & (FLAG_ESTOP | FLAG_ARM_LIMIT)) on = (ms / 100) & 1;
  else if (g_latched & FLAG_BOOT) on = (ms / 500) & 1;
  else on = true;
  digitalWrite(PIN_LED, on ? HIGH : LOW);
}

// =====================================================================================
void setup() {
  pinMode(PIN_STEP, OUTPUT);
  pinMode(PIN_DIR, OUTPUT);
  pinMode(PIN_EN, OUTPUT);
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_STEP, LOW);
  digitalWrite(PIN_DIR, (true != DIR_INVERT) ? HIGH : LOW);  // matches g_dirPin = true
  driverEnable(false);  // boot: driver off until the first CMD_RESET
#if USE_ESTOP_BUTTON
  pinMode(PIN_ESTOP, INPUT_PULLUP);
#endif
  pinMode(PIN_ENC_A, ENC_USE_PULLUPS ? INPUT_PULLUP : INPUT);
  pinMode(PIN_ENC_B, ENC_USE_PULLUPS ? INPUT_PULLUP : INPUT);

#if defined(__AVR__)
  g_stepOut = portOutputRegister(digitalPinToPort(PIN_STEP));
  g_stepMask = digitalPinToBitMask(PIN_STEP);
  g_dirOut = portOutputRegister(digitalPinToPort(PIN_DIR));
  g_dirMask = digitalPinToBitMask(PIN_DIR);
  g_encAIn = portInputRegister(digitalPinToPort(PIN_ENC_A));
  g_encAMask = digitalPinToBitMask(PIN_ENC_A);
  g_encBIn = portInputRegister(digitalPinToPort(PIN_ENC_B));
  g_encBMask = digitalPinToBitMask(PIN_ENC_B);
#endif

  // Encoder: the pendulum hangs at rest now -> count 0 == alpha = pi.
  g_encPrev = encRead();
  g_encCount = 0;
  resetEncoderRing(0);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_A), encoderISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(PIN_ENC_B), encoderISR, CHANGE);

  Serial.begin(SERIAL_BAUD);
  g_latched = FLAG_BOOT;
  g_lastRxMs = millis();
  startStepTimer();
}

void loop() {
  static uint32_t lastVelUs = micros();
#if !defined(ARDUINO_ARCH_ESP32) && !defined(__AVR__)
  pollStepTick();
#endif
  serviceSerial();
  const uint32_t now = micros();
  if ((uint32_t)(now - lastVelUs) >= VEL_PERIOD_US) {
    lastVelUs += VEL_PERIOD_US;
    if ((uint32_t)(now - lastVelUs) > 10UL * VEL_PERIOD_US) lastVelUs = now;  // stalled: resync
    velocityLoop();
    serviceLed();
  }
}
