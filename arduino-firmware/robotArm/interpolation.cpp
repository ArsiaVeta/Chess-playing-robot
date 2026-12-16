#include <Arduino.h>
#include "interpolation.h"

void Interpolation::setCurrentPos(Point point) {
  current = point;
  progress = 1.0f;
}

void Interpolation::setInterpolation(Point destination, float speed) {
  start = current;
  target = destination;
  float dx = target.xmm - start.xmm;
  float dy = target.ymm - start.ymm;
  float dz = target.zmm - start.zmm;
  float de = fabsf(target.emm - start.emm);
  float distance = max(sqrtf(dx * dx + dy * dy + dz * dz), de);
  if (distance == 0.0f) {
    setCurrentPos(target);
    return;
  }

  if (speed == 0.0f) { // F0 and omitted F use the existing automatic speed.
    speed = max(sqrtf(distance) * 10.0f, 5.0f);
  }

  timeFraction = 0.0f;
  timeFactor = speed / distance;
  progress = 0.0f;
  maxProgressStep = 0.25f / distance;
  sampleTime = micros();
}

bool Interpolation::updateActualPosition() {
  unsigned long now = micros();
  unsigned long elapsed = now - sampleTime;
  if (isFinished() || elapsed < 1000) {
    return false;
  }
  sampleTime = now;

  // The caller waits for all axes to reach each sample. Cap how far the
  // next sample can advance if the motors or the serial handler lagged.
  timeFraction = min(1.0f, timeFraction + min(elapsed, 2000UL) * 1.0e-6f * timeFactor);
  float desiredProgress = timeFraction >= 1.0f ? 1.0f : (1.0f - cosf(timeFraction * PI)) * 0.5f;
  progress = min(desiredProgress, progress + maxProgressStep);
  if (isFinished()) {
    current = target;
  } else {
    current.xmm = start.xmm + progress * (target.xmm - start.xmm);
    current.ymm = start.ymm + progress * (target.ymm - start.ymm);
    current.zmm = start.zmm + progress * (target.zmm - start.zmm);
    current.emm = start.emm + progress * (target.emm - start.emm);
  }
  return true;
}

bool Interpolation::isFinished() const {
  return progress >= 1.0f;
}

Point Interpolation::getPosmm() const {
  return current;
}
