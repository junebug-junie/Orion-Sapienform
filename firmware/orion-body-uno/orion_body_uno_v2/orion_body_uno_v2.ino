// Orion body Uno firmware v2.2 — FlySky RC + Pi protocol v2.
// v2.2 (2026-12-27): reads the kit's own sensors (front distance, three line
// sensors, motion chip, battery divider) and reports them on an "s" line. The
// driving rules did not change: nothing here acts on a reading.
// v2.1 (2026-12-25): Pi speed cap 255 (was 120). Full RC stick 180 (was 120).
// ELEGOO Smart Robot Car V4.0 / TB6612. Hermes /dev/ttyUSB0, 115200 8N1.
//
// All protocol and arbitration rules live in orion_body_proto.h (shared with
// the host test harness). This file only does pins, timing, and I/O.
//
// E_STOP sense: set ESTOP_SENSE_FITTED to 1 only after the NC latch from
// issue #4449 is wired: NC contact from ESTOP_SENSE_PIN to GND, so the pin
// reads LOW when the button is out (normal) and HIGH when pressed OR when the
// wire breaks (fail-safe). Until then telemetry reports estop=nf.

#include <Wire.h>
#include <avr/wdt.h>
#include "orion_body_proto.h"

#define ESTOP_SENSE_FITTED 0

const int RC_STEER_PIN = 11;
const int RC_THROTTLE_PIN = 10;
// A0 is also the kit's right line sensor. Until the E_STOP is fitted the line
// sensor has the pin. When ESTOP_SENSE_FITTED is 1 the E_STOP has it, that line
// sensor must be unplugged, and its reading says -1 (not read). Pick the pin
// again before fitting: see the README, "E_STOP".
const int ESTOP_SENSE_PIN = A0;

// The kit's own sensors. Pins from ELEGOO's stock V4.0 source
// (DeviceDriverSet_xxx0.h, SmartRobotCarV4.0_V1_20220303).
const int DIST_TRIG_PIN = 13;
const int DIST_ECHO_PIN = 12;
const int LINE_LEFT_PIN = A2;
const int LINE_MIDDLE_PIN = A1;
const int LINE_RIGHT_PIN = A0;
const int VOLT_PIN = A3;
const uint8_t IMU_ADDR = 0x68;  // motion chip on A4 (SDA) and A5 (SCL)
const unsigned long PING_EVERY_MS = 60;     // sooner, and it hears the last ping
const unsigned long IMU_RETRY_MS = 2000;

const int PIN_Motor_PWMA = 5;   // Right motor speed
const int PIN_Motor_PWMB = 6;   // Left motor speed
const int PIN_Motor_AIN_1 = 7;  // Right motor direction
const int PIN_Motor_BIN_1 = 8;  // Left motor direction
const int PIN_Motor_STBY = 3;

const bool THROTTLE_REVERSE = false;
const bool STEERING_REVERSE = false;
const bool RIGHT_MOTOR_REVERSE = false;
const bool LEFT_MOTOR_REVERSE = false;
const int DEADZONE = 35;

obp::State st;
obp::LineBuf lb;
char outLine[obp::OUT_MAX];
obp::Senses senses = {obp::DIST_NOT_FITTED, {obp::LINE_NOT_READ, obp::LINE_NOT_READ, obp::LINE_NOT_READ},
                      false, {0, 0, 0}, {0, 0, 0}, 0};
bool imuReady = false;
unsigned long imuNextTry = 0;
unsigned long lastPing = 0;
bool echoHigh = false;            // the echo line was still high at the last ping
unsigned long echoHighFrom = 0;

// Reset cause. Optiboot clears MCUSR and passes its old value in r2, so
// read both. Runs in .init3, before main(), and disables the watchdog so a
// WDT reset cannot loop (the WDT stays armed across a reset on AVR).
uint8_t resetFlags __attribute__((section(".noinit")));
void captureResetFlags() __attribute__((naked, used, section(".init3")));
void captureResetFlags() {
  uint8_t fromBootloader;
  __asm__ __volatile__("mov %0, r2" : "=r"(fromBootloader));
  resetFlags = MCUSR ? MCUSR : fromBootloader;
  MCUSR = 0;
  wdt_disable();
}

int readRcChannel(int pin) {
  unsigned long pulse = pulseIn(pin, HIGH, 25000);
  if (pulse < 900 || pulse > 2100) return 9999;
  int value = map((int)pulse, 1000, 2000, -255, 255);
  value = constrain(value, -255, 255);
  if (abs(value) < DEADZONE) value = 0;
  return value;
}

void setOneMotor(int pwmPin, int dirPin, int speedValue, bool reverseMotor) {
  speedValue = constrain(speedValue, -255, 255);
  if (reverseMotor) speedValue = -speedValue;
  if (speedValue > 0) {
    digitalWrite(dirPin, HIGH);
    analogWrite(pwmPin, speedValue);
  } else if (speedValue < 0) {
    digitalWrite(dirPin, LOW);
    analogWrite(pwmPin, -speedValue);
  } else {
    analogWrite(pwmPin, 0);
  }
}

void applyOutputs() {
  digitalWrite(PIN_Motor_STBY, st.stby ? HIGH : LOW);
  int l = constrain(st.left, -obp::MAX_SPEED, obp::MAX_SPEED);
  int r = constrain(st.right, -obp::MAX_SPEED, obp::MAX_SPEED);
  setOneMotor(PIN_Motor_PWMA, PIN_Motor_AIN_1, r, RIGHT_MOTOR_REVERSE);
  setOneMotor(PIN_Motor_PWMB, PIN_Motor_BIN_1, l, LEFT_MOTOR_REVERSE);
}

uint32_t newSession() {
  // Many rounds, and none is shifted out: A1 and A2 carry line sensors, so
  // only their last bits are noise. A0 may be the E_STOP sense.
  uint32_t v = 0;
  for (int i = 0; i < 40; i++) {
    v = v * 33u ^ (uint32_t)analogRead(A1 + (i % 3)) ^ (uint32_t)micros();
  }
  v ^= (uint32_t)random(0x7fffffffL);
  return v ? v : 1u;
}

const char *resetWord(uint8_t f) {
  if (f & _BV(WDRF)) return "wdt";
  if (f & _BV(BORF)) return "bod";
  if (f & _BV(EXTRF)) return "ext";
  if (f & _BV(PORF)) return "por";
  return "other";
}

void pollSerial() {
  while (Serial.available() > 0) {
    int r = obp::linebuf_feed(lb, (char)Serial.read());
    if (r == 1) {
      obp::handle_line(st, lb.buf, millis(), outLine, sizeof(outLine));
      if (outLine[0]) Serial.println(outLine);
    } else if (r == -1) {
      st.faults |= obp::FAULT_OVERFLOW;
      Serial.println("err overflow");
    }
  }
}

bool imuWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

// Wake the chip: +-2 g, +-500 deg/s, 10 Hz low-pass so motor buzz is not tilt.
bool imuStart() {
  return imuWrite(0x6B, 0x01) && imuWrite(0x1A, 0x05) && imuWrite(0x1B, 0x08) && imuWrite(0x1C, 0x00);
}

int16_t imuWord() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)(((uint16_t)hi << 8) | lo);
}

void readImu(unsigned long now) {
  senses.imu = false;
  if (!imuReady) {
    if ((long)(now - imuNextTry) < 0) return;
    imuNextTry = now + IMU_RETRY_MS;
    imuReady = imuStart();
    return;  // the first reading is due next loop
  }
  Wire.beginTransmission(IMU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(IMU_ADDR, (uint8_t)14) != 14) {
    imuReady = false;  // gone: say nf, and try to wake it again later
    imuNextTry = now + IMU_RETRY_MS;
    return;
  }
  for (int i = 0; i < 3; i++) senses.acc_mg[i] = obp::raw_to_mg(imuWord());
  imuWord();  // the chip's temperature
  for (int i = 0; i < 3; i++) senses.gyr_dps[i] = obp::raw_to_dps(imuWord());
  senses.imu = true;
}

// At most about 15 ms. The sensor raises the echo line by itself just after the
// ping is sent, whatever is in front of it: 3 ms is the wait for that, and no line
// up means no sensor. How long the line then stays up is the distance: 12 ms, 2 m.
int readDistance(unsigned long now) {
  if (digitalRead(DIST_ECHO_PIN) == HIGH) {  // still waiting for the last ping, or no sensor there
    if (!echoHigh) echoHighFrom = now;
    echoHigh = true;
    return obp::dist_while_high(now - echoHighFrom);
  }
  echoHigh = false;
  digitalWrite(DIST_TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(DIST_TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(DIST_TRIG_PIN, LOW);
  unsigned long t0 = micros();
  while (digitalRead(DIST_ECHO_PIN) == LOW) {
    if (micros() - t0 > 3000UL) return obp::dist_from_echo(false, false, 0);
  }
  t0 = micros();
  while (digitalRead(DIST_ECHO_PIN) == HIGH) {
    if (micros() - t0 > obp::ECHO_MAX_US) return obp::dist_from_echo(true, false, 0);
  }
  return obp::dist_from_echo(true, true, micros() - t0);
}

void readSenses() {
  unsigned long now = millis();
  if (now - lastPing >= PING_EVERY_MS) {
    lastPing = now;
    senses.dist_cm = readDistance(now);
  }
  senses.line[0] = analogRead(LINE_LEFT_PIN);
  senses.line[1] = analogRead(LINE_MIDDLE_PIN);
#if ESTOP_SENSE_FITTED
  senses.line[2] = obp::LINE_NOT_READ;
#else
  senses.line[2] = analogRead(LINE_RIGHT_PIN);
#endif
  senses.volt_raw = analogRead(VOLT_PIN);
  readImu(now);
}

void setup() {
  Serial.begin(115200);
  pinMode(RC_STEER_PIN, INPUT);
  pinMode(RC_THROTTLE_PIN, INPUT);
  pinMode(PIN_Motor_PWMA, OUTPUT);
  pinMode(PIN_Motor_PWMB, OUTPUT);
  pinMode(PIN_Motor_AIN_1, OUTPUT);
  pinMode(PIN_Motor_BIN_1, OUTPUT);
  pinMode(PIN_Motor_STBY, OUTPUT);
  pinMode(DIST_TRIG_PIN, OUTPUT);
  pinMode(DIST_ECHO_PIN, INPUT_PULLUP);  // unplugged reads high, not noise
#if ESTOP_SENSE_FITTED
  pinMode(ESTOP_SENSE_PIN, INPUT_PULLUP);
#endif
  randomSeed(analogRead(A1) ^ (analogRead(A2) << 4) ^ micros());

  uint8_t bootFaults = 0;
  if (resetFlags & _BV(WDRF)) bootFaults |= obp::FAULT_WDT_RESET;
  if (resetFlags & _BV(BORF)) bootFaults |= obp::FAULT_BROWNOUT;
  obp::init(st, newSession(), ESTOP_SENSE_FITTED != 0, bootFaults);
  obp::linebuf_init(lb);
  applyOutputs();

  Serial.print("boot orion-body-uno ");
  Serial.print(obp::FW_VERSION);
  Serial.print(" proto=2 session=");
  char hex[9];
  snprintf(hex, sizeof(hex), "%08lx", (unsigned long)st.session);
  Serial.print(hex);
  Serial.print(" reset=");
  Serial.println(resetWord(resetFlags));

  Wire.begin();
  Wire.setWireTimeout(3000, true);  // a stuck bus costs 3 ms, never a hang

  // Hardware watchdog: a hung loop resets the Uno, and a reset always comes
  // up with motors stopped and a new session.
  wdt_enable(WDTO_500MS);
}

void loop() {
  wdt_reset();
  pollSerial();
#if ESTOP_SENSE_FITTED
  obp::on_estop_sense(st, digitalRead(ESTOP_SENSE_PIN) == HIGH, newSession());
#endif

  int steering = readRcChannel(RC_STEER_PIN);
  int throttle = readRcChannel(RC_THROTTLE_PIN);
  bool rcLost = (steering == 9999 || throttle == 9999);
  if (!rcLost) {
    if (THROTTLE_REVERSE) throttle = -throttle;
    if (STEERING_REVERSE) steering = -steering;
    throttle = map(throttle, -255, 255, -obp::RC_MAX_SPEED, obp::RC_MAX_SPEED);
    steering = map(steering, -255, 255, -obp::RC_MAX_SPEED, obp::RC_MAX_SPEED);
  }
  wdt_reset();
  pollSerial();
  obp::step(st, steering, throttle, rcLost, millis());
  applyOutputs();

  obp::telemetry(st, millis(), outLine, sizeof(outLine));
  Serial.println(outLine);

  // Sensors last: the motors already have this loop's orders. They cost up to
  // about 20 ms, so the pause that used to be 20 ms is 5.
  wdt_reset();
  readSenses();
  obp::senses_line(senses, millis(), outLine, sizeof(outLine));
  Serial.println(outLine);
  delay(5);
}
