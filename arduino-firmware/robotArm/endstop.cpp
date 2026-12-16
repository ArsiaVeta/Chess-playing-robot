#include <Arduino.h>
#include "config.h"
#include "endstop.h"

Endstop::Endstop(int pin, int dir, int step, int enable, int active, int offset, int dwell)
    : minPin(pin), dirPin(dir), stepPin(step), enablePin(enable), switchInput(active),
      stepOffset(offset), interval(dwell) {
  pinMode(minPin, INPUT_PULLUP);
}

bool Endstop::triggered() const {
  return digitalRead(minPin) == switchInput;
}

void Endstop::start(bool direction) {
  towards = direction;
  seeking = true;
  stable = 0;
  remaining = stepOffset;
  started = millis();
  lastPulse = micros();
  digitalWrite(enablePin, LOW);
  digitalWrite(dirPin, towards);
}

// One pulse at most per loop. This also leaves serial OFF available when a
// switch is missing. Require several consecutive reads before changing phase.
Endstop::Result Endstop::update() {
  if (millis() - started >= HOME_TIMEOUT_MS) return FAILED;
  const unsigned long now = micros();
  if (now - lastPulse < interval) return RUNNING;
  lastPulse = now;
  if (seeking) {
    if (triggered()) {
      if (++stable >= 3) {
        seeking = false;
        digitalWrite(dirPin, !towards);
      }
      return RUNNING;
    }
    stable = 0;
  } else {
    if (remaining == 0) return stepOffset > 0 && triggered() ? FAILED : COMPLETE;
    --remaining;
  }
  delayMicroseconds(5);
  digitalWrite(stepPin, HIGH);
  delayMicroseconds(4);
  digitalWrite(stepPin, LOW);
  return RUNNING;
}
