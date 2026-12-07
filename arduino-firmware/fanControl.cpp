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
    digitalWrite(pin, HIGH);
  } else {
    disable();
  }
}

void FanControl::disable() {
  state = false;
  disabledAt = millis();
  update();
}

void FanControl::update() {
  if (!state && millis() - disabledAt >= fan_delay) {
    digitalWrite(pin, LOW);
  }
}
