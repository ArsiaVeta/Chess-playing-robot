#include <Arduino.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__AVR_ATmega2560__)
#error Select Arduino Mega 2560 with ATmega2560 for the RAMPS 1.4 pinout.
#endif

struct Axis {
  char name;
  uint8_t step;
  uint8_t direction;
  uint8_t enable;
};

// RAMPS 1.4 STEP, DIR, EN. Direction is the raw pin level for this test.
constexpr Axis axes[] = {{'X', 54, 55, 38}, {'Y', 60, 61, 56}, {'Z', 46, 48, 62}};
constexpr int maxPulses = 200;
constexpr uint32_t pulseIntervalUs = 5000;
constexpr uint8_t pulseHighUs = 4;
constexpr int8_t noAxis = -1;

int8_t enabledAxis = noAxis;
uint16_t pulsesRemaining = 0;
uint32_t lastPulseAt = 0;

char input[24];
uint8_t inputLength = 0;
bool discardInput = false;

bool isSpace(char value) {
  return value == ' ' || value == '\t';
}

int8_t axisIndex(char name) {
  for (uint8_t index = 0; index < sizeof(axes) / sizeof(axes[0]); ++index) {
    if (axes[index].name == name) {
      return index;
    }
  }
  return noAxis;
}

void disableOutput(uint8_t pin) {
  digitalWrite(pin, HIGH);
  pinMode(pin, OUTPUT);
}

void setup() {
  for (const Axis& axis : axes) {
    disableOutput(axis.enable);
  }
  disableOutput(24); // RAMPS E0 enable
  disableOutput(30); // RAMPS E1 enable

  for (const Axis& axis : axes) {
    digitalWrite(axis.step, LOW);
    pinMode(axis.step, OUTPUT);
    digitalWrite(axis.direction, LOW);
    pinMode(axis.direction, OUTPUT);
  }

  Serial.begin(9600);
  Serial.println(F("READY RAMPS stepper jog. All axes off."));
}

void handleCommand(char* line) {
  while (isSpace(*line)) {
    ++line;
  }
  char* end = line + strlen(line);
  while (end > line && isSpace(end[-1])) {
    *--end = '\0';
  }
  if (*line == '\0') {
    return;
  }

  if (strcmp(line, "STOP") == 0) {
    pulsesRemaining = 0;
    Serial.println(F("STOPPED"));
    return;
  }
  if (strcmp(line, "OFF") == 0) {
    pulsesRemaining = 0;
    if (enabledAxis != noAxis) {
      digitalWrite(axes[enabledAxis].enable, HIGH);
      enabledAxis = noAxis;
    }
    Serial.println(F("OFF"));
    return;
  }
  if (strcmp(line, "STATUS") == 0) {
    if (enabledAxis == noAxis) {
      Serial.println(F("STATE OFF"));
    } else {
      Serial.print(F("STATE "));
      Serial.print(axes[enabledAxis].name);
      Serial.println(pulsesRemaining ? F(" MOVING") : F(" IDLE"));
    }
    return;
  }

  if (pulsesRemaining != 0) {
    Serial.println(F("ERR Busy"));
    return;
  }
  if (strncmp(line, "ENABLE", 6) == 0 && isSpace(line[6])) {
    const char* axisName = line + 7;
    while (isSpace(*axisName)) {
      ++axisName;
    }
    const int8_t axis = axisIndex(*axisName);
    if (axis == noAxis || axisName[1] != '\0') {
      Serial.println(F("ERR Use ENABLE X, ENABLE Y or ENABLE Z"));
    } else if (enabledAxis != noAxis && enabledAxis != axis) {
      Serial.println(F("ERR Send OFF before enabling another axis"));
    } else {
      enabledAxis = axis;
      digitalWrite(axes[axis].enable, LOW);
      Serial.println(F("ENABLED"));
    }
    return;
  }

  const int8_t axis = axisIndex(*line);
  if (axis == noAxis || !isSpace(line[1])) {
    Serial.println(F("ERR Use ENABLE, X/Y/Z, STATUS, STOP or OFF"));
    return;
  }
  const char* number = line + 2;
  while (isSpace(*number)) {
    ++number;
  }
  const char* digit = number + (*number == '+' || *number == '-');
  char* numberEnd;
  const long count = strtol(number, &numberEnd, 10);
  if (*digit < '0' || *digit > '9' || *numberEnd != '\0' ||
      count == 0 || count < -maxPulses || count > maxPulses) {
    Serial.println(F("ERR Use a nonzero pulse count between -200 and 200"));
    return;
  }
  if (enabledAxis != axis) {
    Serial.println(F("ERR Enable this axis first"));
    return;
  }

  digitalWrite(axes[axis].direction, count > 0 ? HIGH : LOW);
  pulsesRemaining = count > 0 ? count : -count;
  lastPulseAt = micros();
}

void loop() {
  while (Serial.available() > 0) {
    const char value = Serial.read();
    if (value == '\r' || value == '\n') {
      if (discardInput) {
        Serial.println(F("ERR Invalid or oversized line"));
      } else {
        input[inputLength] = '\0';
        handleCommand(input);
      }
      inputLength = 0;
      discardInput = false;
    } else if (value == '\0' || inputLength == sizeof(input) - 1) {
      discardInput = true;
    } else if (!discardInput) {
      input[inputLength++] = value;
    }
  }

  const uint32_t now = micros();
  if (pulsesRemaining != 0 && now - lastPulseAt >= pulseIntervalUs) {
    const uint8_t stepPin = axes[enabledAxis].step;
    digitalWrite(stepPin, HIGH);
    delayMicroseconds(pulseHighUs);
    digitalWrite(stepPin, LOW);
    lastPulseAt = now;
    if (--pulsesRemaining == 0) {
      Serial.println(F("OK Axis test complete"));
    }
  }
}
