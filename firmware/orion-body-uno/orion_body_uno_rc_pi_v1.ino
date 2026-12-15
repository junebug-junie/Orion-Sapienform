// Orion body Uno firmware v1.2 — FlySky RC + optional Pi serial commands.
// ELEGOO Smart Robot Car V4.0 / TB6612.
//
// RC sticks outside deadzone win and clear any Pi command.
// Else a live Pi TTL may drive (including TX off / sticks centered).
// Out-of-range m speeds or TTL → "err m range" (no silent clamp).
// Pi commands expire (watchdog). No command / expiry → stop.
//
// Serial: 115200 8N1
// Telemetry (always):
//   mode=<rc|pi|stop> steer=.. throttle=.. left=.. right=..
// Commands (newline-terminated):
//   stop
//   m <left> <right> <ttl_ms>     // left/right in [-MAX_SPEED, MAX_SPEED]
//                                 // ttl in [100, MAX_PI_TTL_MS]
// Boot line:
//   boot orion-body-uno v1.2

const int RC_STEER_PIN = 11;
const int RC_THROTTLE_PIN = 10;

const int PIN_Motor_PWMA = 5;   // Right motor speed
const int PIN_Motor_PWMB = 6;   // Left motor speed
const int PIN_Motor_AIN_1 = 7;  // Right motor direction
const int PIN_Motor_BIN_1 = 8;  // Left motor direction
const int PIN_Motor_STBY = 3;

const int MAX_SPEED = 120;
const bool THROTTLE_REVERSE = false;
const bool STEERING_REVERSE = false;
const bool RIGHT_MOTOR_REVERSE = false;
const bool LEFT_MOTOR_REVERSE = false;
const int DEADZONE = 35;

const unsigned long DEFAULT_PI_TTL_MS = 200;
const unsigned long MAX_PI_TTL_MS = 1000;

enum Mode { MODE_STOP = 0, MODE_RC = 1, MODE_PI = 2 };

int piLeft = 0;
int piRight = 0;
unsigned long piDeadlineMs = 0;

String serialLine;

int readRcChannel(int pin) {
  unsigned long pulse = pulseIn(pin, HIGH, 25000);
  if (pulse < 900 || pulse > 2100) {
    return 9999;
  }
  int value = map((int)pulse, 1000, 2000, -255, 255);
  value = constrain(value, -255, 255);
  if (abs(value) < DEADZONE) {
    value = 0;
  }
  return value;
}

void setOneMotor(int pwmPin, int dirPin, int speedValue, bool reverseMotor) {
  speedValue = constrain(speedValue, -255, 255);
  if (reverseMotor) {
    speedValue = -speedValue;
  }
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

void applyMotors(int leftSpeed, int rightSpeed) {
  leftSpeed = constrain(leftSpeed, -MAX_SPEED, MAX_SPEED);
  rightSpeed = constrain(rightSpeed, -MAX_SPEED, MAX_SPEED);
  setOneMotor(PIN_Motor_PWMA, PIN_Motor_AIN_1, rightSpeed, RIGHT_MOTOR_REVERSE);
  setOneMotor(PIN_Motor_PWMB, PIN_Motor_BIN_1, leftSpeed, LEFT_MOTOR_REVERSE);
}

void stopMotors() {
  analogWrite(PIN_Motor_PWMA, 0);
  analogWrite(PIN_Motor_PWMB, 0);
}

void clearPiCommand() {
  piLeft = 0;
  piRight = 0;
  piDeadlineMs = 0;
}

void handleLine(const String &line) {
  if (line.length() == 0) {
    return;
  }
  if (line.equalsIgnoreCase("stop")) {
    clearPiCommand();
    Serial.println("ok stop");
    return;
  }

  // m <left> <right> <ttl_ms>
  if (line.charAt(0) == 'm' || line.charAt(0) == 'M') {
    int left = 0;
    int right = 0;
    long ttl = (long)DEFAULT_PI_TTL_MS;
    int matched = sscanf(line.c_str(), "%*c %d %d %ld", &left, &right, &ttl);
    if (matched < 2) {
      Serial.println("err m parse");
      return;
    }
    if (matched < 3) {
      ttl = (long)DEFAULT_PI_TTL_MS;
    }
    // Reject out-of-range instead of silent clamp (model/act callers must not
    // get full speed from a typo). MIN TTL matches ~loop period floor (100 ms).
    if (ttl < 100 || ttl > (long)MAX_PI_TTL_MS) {
      Serial.println("err m range");
      return;
    }
    if (left < -MAX_SPEED || left > MAX_SPEED || right < -MAX_SPEED || right > MAX_SPEED) {
      Serial.println("err m range");
      return;
    }
    piLeft = left;
    piRight = right;
    piDeadlineMs = millis() + (unsigned long)ttl;
    Serial.print("ok m ");
    Serial.print(piLeft);
    Serial.print(' ');
    Serial.print(piRight);
    Serial.print(' ');
    Serial.println(ttl);
    return;
  }

  Serial.println("err unknown");
}

void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      handleLine(serialLine);
      serialLine = "";
    } else if (serialLine.length() < 64) {
      serialLine += c;
    } else {
      serialLine = "";
      Serial.println("err overflow");
    }
  }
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

  digitalWrite(PIN_Motor_STBY, HIGH);
  stopMotors();
  clearPiCommand();

  Serial.println("boot orion-body-uno v1.2");
}

void loop() {
  pollSerial();

  int steering = readRcChannel(RC_STEER_PIN);
  int throttle = readRcChannel(RC_THROTTLE_PIN);

  int leftSpeed = 0;
  int rightSpeed = 0;
  Mode mode = MODE_STOP;
  bool rcLost = (steering == 9999 || throttle == 9999);

  if (rcLost) {
    steering = 0;
    throttle = 0;
  } else {
    if (THROTTLE_REVERSE) {
      throttle = -throttle;
    }
    if (STEERING_REVERSE) {
      steering = -steering;
    }
    throttle = map(throttle, -255, 255, -MAX_SPEED, MAX_SPEED);
    steering = map(steering, -255, 255, -MAX_SPEED, MAX_SPEED);
  }

  bool rcActive = (!rcLost) && ((abs(steering) > 0) || (abs(throttle) > 0));
  bool piLive = (piDeadlineMs != 0) && ((long)(millis() - piDeadlineMs) < 0);

  if (!piLive && piDeadlineMs != 0) {
    clearPiCommand();
    piLive = false;
  }

  // RC sticks outside deadzone always win. Otherwise Pi may drive
  // (TX off / sticks centered) until its TTL expires.
  if (rcActive) {
    clearPiCommand();
    leftSpeed = constrain(throttle + steering, -MAX_SPEED, MAX_SPEED);
    rightSpeed = constrain(throttle - steering, -MAX_SPEED, MAX_SPEED);
    applyMotors(leftSpeed, rightSpeed);
    mode = MODE_RC;
  } else if (piLive) {
    leftSpeed = piLeft;
    rightSpeed = piRight;
    applyMotors(leftSpeed, rightSpeed);
    mode = MODE_PI;
  } else {
    stopMotors();
    mode = MODE_STOP;
  }

  Serial.print("mode=");
  if (mode == MODE_RC) {
    Serial.print("rc");
  } else if (mode == MODE_PI) {
    Serial.print("pi");
  } else {
    Serial.print("stop");
  }
  Serial.print(" steer=");
  Serial.print(steering);
  Serial.print(" throttle=");
  Serial.print(throttle);
  Serial.print(" left=");
  Serial.print(leftSpeed);
  Serial.print(" right=");
  Serial.println(rightSpeed);

  delay(20);
}
