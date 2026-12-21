#include "fanControl.h"
#include <Arduino.h>


FanControl::FanControl(int aPin, int aFanDelay) {
  fan_delay = aFanDelay * 1000UL;
  disabledAt = 0;
  pin = aPin;
  pinMode(pin , OUTPUT);
  digitalWrite(pin , LOW);
  state = false;
}

void FanControl::enable(bool value) {
  if (value) {
    state = true;
    cooling = false;
    digitalWrite(pin, HIGH);
  } else {
    disable();
  }
}

void FanControl::disable() {
  if (!state) return;
  state = false;
  cooling = true;
  disabledAt = millis();
  update();
}

void FanControl::update() {
  if (cooling && millis() - disabledAt >= fan_delay) {
    cooling = false;
    digitalWrite(pin, LOW);
  }
}
