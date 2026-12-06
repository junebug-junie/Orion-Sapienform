// FlySky RC control for ELEGOO Smart Robot Car V4.0
// Receiver CH1 signal -> Elegoo Servo2 signal pin 11
// Receiver CH2 signal -> Elegoo Servo1 signal pin 10
//
// CH1 = steering wheel
// CH2 = trigger/throttle

const int RC_STEER_PIN = 11;
const int RC_THROTTLE_PIN = 10;

// ELEGOO TB6612 motor pins
const int PIN_Motor_PWMA = 5;  // Right motor speed
const int PIN_Motor_PWMB = 6;  // Left motor speed
const int PIN_Motor_AIN_1 = 7; // Right motor direction
const int PIN_Motor_BIN_1 = 8; // Left motor direction
const int PIN_Motor_STBY  = 3; // Motor standby

// Start gentle. Increase later if it works.
const int MAX_SPEED = 120;

// Flip these if directions are backwards
const bool THROTTLE_REVERSE = false;
const bool STEERING_REVERSE = false;
const bool RIGHT_MOTOR_REVERSE = false;
const bool LEFT_MOTOR_REVERSE = false;

const int DEADZONE = 35;

int readRcChannel(int pin) {
  unsigned long pulse = pulseIn(pin, HIGH, 25000);

  // No signal = stop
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

void stopMotors() {
  analogWrite(PIN_Motor_PWMA, 0);
  analogWrite(PIN_Motor_PWMB, 0);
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
}

void loop() {
  int steering = readRcChannel(RC_STEER_PIN);
  int throttle = readRcChannel(RC_THROTTLE_PIN);

  if (steering == 9999 || throttle == 9999) {
    stopMotors();
    return;
  }

  if (THROTTLE_REVERSE) {
    throttle = -throttle;
  }

  if (STEERING_REVERSE) {
    steering = -steering;
  }

  throttle = map(throttle, -255, 255, -MAX_SPEED, MAX_SPEED);
  steering = map(steering, -255, 255, -MAX_SPEED, MAX_SPEED);

  // Tank/differential mixing
  int leftSpeed = throttle + steering;
  int rightSpeed = throttle - steering;

  leftSpeed = constrain(leftSpeed, -MAX_SPEED, MAX_SPEED);
  rightSpeed = constrain(rightSpeed, -MAX_SPEED, MAX_SPEED);

  setOneMotor(PIN_Motor_PWMA, PIN_Motor_AIN_1, rightSpeed, RIGHT_MOTOR_REVERSE);
  setOneMotor(PIN_Motor_PWMB, PIN_Motor_BIN_1, leftSpeed, LEFT_MOTOR_REVERSE);

  Serial.print("steer=");
  Serial.print(steering);
  Serial.print(" throttle=");
  Serial.print(throttle);
  Serial.print(" left=");
  Serial.print(leftSpeed);
  Serial.print(" right=");
  Serial.println(rightSpeed);

  delay(20);
}