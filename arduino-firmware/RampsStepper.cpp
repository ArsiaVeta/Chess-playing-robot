#include <Arduino.h>
#include "RampsStepper.h"

RampsStepper::RampsStepper(int aStepPin, int aDirPin, int aEnablePin, bool aInverse) {
  setReductionRatio(1, 3200);
  stepPin = aStepPin;
  dirPin = aDirPin;
  enablePin = aEnablePin;
  inverse = aInverse;
  stepperStepPosition = 0;
  digitalWrite(enablePin, HIGH);
  pinMode(enablePin, OUTPUT);
  digitalWrite(stepPin, LOW);
  pinMode(stepPin, OUTPUT);
  pinMode(dirPin, OUTPUT);
  disable();
}

void RampsStepper::enable(bool value) {
  if (!value) {
    disable();
    return;
  }
  enabled = true;
  lastStepAt = micros();
  digitalWrite(enablePin, LOW);
}

void RampsStepper::disable() {
  digitalWrite(enablePin, HIGH);
  enabled = false;
  stepperStepTargetPosition = stepperStepPosition;
}

bool RampsStepper::isOnPosition() const {
  return stepperStepPosition == stepperStepTargetPosition;
}

long RampsStepper::getPosition() const {
  return stepperStepPosition;
}

void RampsStepper::setPosition(long value) {
  stepperStepPosition = value;
  stepperStepTargetPosition = value;
}

void RampsStepper::stepToPosition(long value) {
  stepperStepTargetPosition = value;
}

void RampsStepper::stepRelative(long value) {
  value += stepperStepPosition;
  stepToPosition(value);
}

float RampsStepper::getPositionRad() const {
  return stepperStepPosition / radToStepFactor;
}

void RampsStepper::setPositionRad(float rad) {
  setPosition(lroundf(rad * radToStepFactor));
}

void RampsStepper::stepToPositionRad(float rad) {
  stepToPosition(lroundf(rad * radToStepFactor));
}

void RampsStepper::stepRelativeRad(float rad) {
  stepRelative(rad * radToStepFactor);
}

void RampsStepper::update(unsigned int intervalUs) {
  if (!enabled || isOnPosition()) {
    return;
  }
  unsigned long now = micros();
  if (now - lastStepAt < intervalUs) {
    return;
  }

  bool forward = stepperStepTargetPosition > stepperStepPosition;
  digitalWrite(dirPin, forward ? inverse : !inverse);
  delayMicroseconds(4);
  digitalWrite(stepPin, HIGH);
  delayMicroseconds(4);
  digitalWrite(stepPin, LOW);
  stepperStepPosition += forward ? 1 : -1;
  lastStepAt = now;
}

void RampsStepper::setReductionRatio(float gearRatio, int stepsPerRev) {
  radToStepFactor = gearRatio * stepsPerRev / 2 / PI;
};
