// Rotary inverted pendulum (Furuta pendulum) - ESP32 + DRV8825 stepper + 600 PPR encoder
//
// Mechanics (from the 3D parts): motor stands upright (shaft up). "Stepper shaft connector" sits on the
// shaft and carries the encoder with its axis horizontal. "Encoder stick" hangs from the encoder shaft
// about 50 mm away from the motor axis. Turning the motor swings the stick sideways; by moving the
// motor back and forth the program swings the stick up and balances it upright.
//
// Wiring:
//   Driver:  STEP -> D26   DIR -> D27   EN -> D25   GND -> GND
//            Driver SLP + RST -> 3V3, Vref 0.6 V, 12 V supply
//            DIP switches: M0 OFF, M1 OFF, M2 ON  (1/16 microstep - must match MICROSTEPS)
//   Encoder: A (green) -> D32   B (white) -> D33   VCC (red) -> VIN   GND (black) -> GND
//
// IMPORTANT: the encoder rotates with the motor, so its cable twists. Leave enough slack for the
// arm to turn +/-180 degrees. The program stops the motor if the arm goes past ARM_LIMIT_DEG.
//
// Serial Monitor 115200 baud, type a letter + Enter:
//   s = start: swing the stick up and balance it (calibrates first if needed)
//   b = balance only: you lift the stick upright by hand, the motor takes over
//   x = stop and return the arm to the centre
//   c = calibrate again (stick must hang still)
//   + / - = stronger / weaker swing-up
//   d = disable driver (motor free)   e = enable driver (current position becomes the centre)
//   t = telemetry on/off              h = help
//
// Before the first start: disable the driver (d), turn the arm by hand so the encoder cable is relaxed,
// enable it again (e), let the stick hang still, then press s.

// ======================= pins =======================
#define STEP_PIN 26
#define DIR_PIN  27
#define EN_PIN   25
#define LED_PIN  2     // ON while balancing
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
const float    DEFAULT_A      = 150.0f;         // used if the swing period can't be measured
const float    PEND_A_OVERRIDE = 0.0f;          // set > 0 to skip measuring (a = (2*pi/period)^2)
float          swingAccel     = 150.0f;         // swing-up strength, rad/s^2 (+ / - keys)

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
enum Mode { IDLE, STOPPING, HOMING, WAIT_CATCH, SWING, BALANCE };
const char *MODE_NAMES[] = {"IDLE", "STOPPING", "HOMING", "WAIT_CATCH", "SWING_UP", "BALANCE"};
Mode mode = IDLE;

bool  driverEnabled = false;
bool  calibrated    = false;
bool  autoSwing     = true;     // after a fall: swing up again (s) or wait for the hand (b)
bool  telemetry     = true;
int32_t armZero     = 0;        // stepPos of the arm centre
long  encZero       = 0;        // encoder count with the stick hanging straight down
int   encSign       = 1;        // makes the stick angle positive in the arm's forward direction
float pendA         = DEFAULT_A;                      // m*g*l/J  (1/s^2)
float pendB         = ARM_RADIUS * DEFAULT_A / GRAVITY;
float K1, K2, K3, K4;                                 // balance gains
float armVel        = 0;        // commanded arm speed, rad/s
float lastU         = 0;        // arm acceleration actually applied last cycle
float obsPsi = 0, obsPsiD = 0;  // estimated stick angle (0 = down) and speed

// ======================= helpers =======================
float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
float wrapPi(float x) { return atan2f(sinf(x), cosf(x)); }
float armAngle() { return (float)(stepPos - armZero) * TWO_PI / STEPS_PER_REV; }
float psiMeasured() { return encSign * (float)(readEncoder() - encZero) * TWO_PI / ENC_CPR; }

void setDriver(bool on) {
  armVel = 0;
  setArmVelocity(0);
  digitalWrite(EN_PIN, on ? LOW : HIGH);
  driverEnabled = on;
  if (on) armZero = stepPos;            // where the arm is now becomes the centre
  mode = IDLE;
  digitalWrite(LED_PIN, LOW);
  Serial.println(on ? "Driver ENABLED (current arm position = centre)"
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
  Serial.println();
  Serial.println("=== Calibration: let the stick hang down and keep your hands off ===");
  blockingHome(5000);
  if (!waitStill(1500, 20000)) {
    Serial.println("Calibration FAILED: the stick never stopped moving.");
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
  Serial.printf("Kick test: encoder moved %ld counts\n", delta);
  if (labs(delta) < 8) {
    Serial.println("Calibration FAILED: encoder barely moved. Check motor (does it turn?) and encoder wiring.");
    return false;
  }
  encSign = (delta < 0) ? 1 : -1;

  // 2) Natural swing period -> pendulum constant a = (2*pi/T)^2
  float period = measurePeriod(3000);
  if (PEND_A_OVERRIDE > 0) {
    pendA = PEND_A_OVERRIDE;
    Serial.printf("Using PEND_A_OVERRIDE a = %.1f\n", pendA);
  } else if (period > 0.2f && period < 1.5f) {
    pendA = sq(TWO_PI / period);
    Serial.printf("Swing period %.3f s  ->  a = %.1f 1/s^2\n", period, pendA);
  } else {
    pendA = DEFAULT_A;
    Serial.printf("Could not measure swing period (stick stops too fast?) - using default a = %.0f\n", pendA);
  }
  pendB = ARM_RADIUS * pendA / GRAVITY;
  computeGains();

  // 3) Back to centre, settle, re-zero the hanging position
  blockingHome(5000);
  waitStill(1500, 20000);
  encZero = readEncoder();
  resetObserver();

  Serial.printf("Encoder sign %d | a=%.1f b=%.3f | gains K1=%.1f K2=%.1f K3=%.1f K4=%.1f\n",
                encSign, pendA, pendB, K1, K2, K3, K4);
  Serial.println("Calibration done.");
  calibrated = true;
  return true;
}

// ======================= control loop (1 kHz) =======================
void controlStep() {
  if (!driverEnabled) return;

  float th = armAngle();
  observerUpdate(psiMeasured(), lastU);
  float alpha  = wrapPi(obsPsi - PI);                     // 0 = upright
  float energy = obsPsiD * obsPsiD / (2.0f * pendA) + 1.0f - cosf(obsPsi);   // 0 down, 2 up
  float catchRad = radians(CATCH_DEG), fallRad = radians(FALL_DEG);
  float vLimit = V_MAX;
  float u = 0;

  if ((mode == SWING || mode == BALANCE || mode == WAIT_CATCH) && fabsf(th) > radians(ARM_LIMIT_DEG)) {
    Serial.println("!! Arm limit reached - stopping (check cable / tune swing-up)");
    mode = STOPPING;
  }

  if (mode == BALANCE && fabsf(alpha) > fallRad) {
    Serial.println("Stick fell");
    mode = autoSwing ? SWING : WAIT_CATCH;
  }
  if ((mode == SWING || mode == WAIT_CATCH) && fabsf(alpha) < catchRad) {
    Serial.println("Caught - BALANCING");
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
        Serial.println("Arm at centre - IDLE");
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
        Serial.printf("  swing peak %5.1f deg (180 = upright) | arm %6.1f deg | energy %.2f\n",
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
  Serial.println();
  Serial.println("Commands (letter + Enter):");
  Serial.println("  s = swing up + balance     b = balance only (lift stick by hand)");
  Serial.println("  x = stop + centre arm      c = calibrate (stick hanging still)");
  Serial.println("  + / - = swing-up strength  < / > = energy target    t = telemetry on/off");
  Serial.println("  d = disable driver         e = enable driver      h = help");
  Serial.printf("Swing-up strength: %.0f rad/s^2   Calibrated: %s\n", swingAccel, calibrated ? "yes" : "no");
}

void handleSerial() {
  while (Serial.available()) {
    char ch = Serial.read();
    switch (ch) {
      case 's':
        if (!calibrated && !calibrate()) break;
        resetObserver();
        autoSwing = true;
        mode = SWING;
        Serial.println("SWING-UP started (x = stop)");
        break;
      case 'b':
        if (!calibrated && !calibrate()) break;
        resetObserver();
        autoSwing = false;
        mode = WAIT_CATCH;
        Serial.printf("Lift the stick slowly to upright - motor takes over within %.0f deg (x = stop)\n", CATCH_DEG);
        break;
      case 'x':
        if (driverEnabled && mode != IDLE) mode = STOPPING;
        Serial.println("Stopping");
        break;
      case 'c':
        calibrate();
        break;
      case '+':
        swingAccel = fminf(swingAccel + 25.0f, 300.0f);
        Serial.printf("Swing-up strength: %.0f\n", swingAccel);
        break;
      case '-':
        swingAccel = fmaxf(swingAccel - 25.0f, 50.0f);
        Serial.printf("Swing-up strength: %.0f\n", swingAccel);
        break;
      case '>':
        energyTarget = fminf(energyTarget + 0.1f, 3.0f);
        Serial.printf("Energy target: %.1f\n", energyTarget);
        break;
      case '<':
        energyTarget = fmaxf(energyTarget - 0.1f, 1.8f);
        Serial.printf("Energy target: %.1f\n", energyTarget);
        break;
      case 't':
        telemetry = !telemetry;
        Serial.println(telemetry ? "Telemetry ON" : "Telemetry OFF");
        break;
      case 'd': setDriver(false); break;
      case 'e': setDriver(true);  break;
      case 'h': case '?': printHelp(); break;
      case '\r': case '\n': case ' ': break;
      default: Serial.printf("Unknown command '%c' - type h\n", ch);
    }
  }
}

void printTelemetry() {
  static uint32_t last = 0;
  uint32_t interval = (mode == IDLE) ? 1000 : 100;
  if (!telemetry || millis() - last < interval) return;
  last = millis();
  float alphaDeg = degrees(wrapPi(obsPsi - PI));
  float energy = obsPsiD * obsPsiD / (2.0f * pendA) + 1.0f - cosf(obsPsi);
  Serial.printf("%-10s | stick %7.1f deg from upright | arm %7.1f deg | arm speed %6.2f rad/s | energy %4.2f/%.1f\n",
                MODE_NAMES[mode], alphaDeg, degrees(armAngle()), armVel, energy, energyTarget);
}

// ======================= Arduino =======================
void setup() {
  Serial.setTxBufferSize(2048);
  Serial.begin(115200);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);
  digitalWrite(DIR_PIN, HIGH);
  digitalWrite(EN_PIN, HIGH);

  pinMode(ENC_A, INPUT_PULLUP);
  pinMode(ENC_B, INPUT_PULLUP);
  encState = (digitalRead(ENC_A) << 1) | digitalRead(ENC_B);
  attachInterrupt(digitalPinToInterrupt(ENC_A), onEncoderEdge, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_B), onEncoderEdge, CHANGE);

  stepTimer = timerBegin(1000000);                         // 1 MHz timer clock
  timerAttachInterrupt(stepTimer, &onStepTimer);
  timerAlarm(stepTimer, 1000000 / STEP_TICK_HZ, true, 0);  // every 25 us

  computeGains();
  delay(1500);
  Serial.println();
  Serial.println("=== Rotary inverted pendulum ===");
  setDriver(true);
  encZero = readEncoder();
  resetObserver();
  printHelp();
  Serial.println("Let the stick hang still, then press s (swing up) or b (balance by hand).");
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
