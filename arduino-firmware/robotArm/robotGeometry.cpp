#include "robotGeometry.h"
#include "config.h"
#include <Arduino.h>
#include <math.h>

static float lawOfCosines(float a, float b, float c) {
  float cosine = (a * a + b * b - c * c) / (2.0f * a * b);
  return acosf(constrain(cosine, -1.0f, 1.0f));
}

RobotGeometry::RobotGeometry() {
  static_assert(0.001 <= L1 && L1 <= 9999.0 && 0.001 <= L2 && L2 <= 9999.0,
                "Default SCARA link lengths are outside the configured range");
  setLengths(L1, L2);
}

bool RobotGeometry::setLengths(float first, float second) {
  if (!(0.001f <= first && first <= 9999.0f && 0.001f <= second && second <= 9999.0f)) {
    return false;
  }
  // Match the millimetre precision of G0/G1 and round the sum only after
  // expressing both lengths as integers.
  const long firstMicrons = lroundf(first * 1000.0f);
  const long secondMicrons = lroundf(second * 1000.0f);
  link1 = firstMicrons / 1000.0f;
  link2 = secondMicrons / 1000.0f;
  referenceX = (firstMicrons + secondMicrons) / 1000.0f;
  return true;
}

bool RobotGeometry::isStraightReference(float x, float y) const {
  return y == 0.0f && fabsf(x - referenceX) < 0.0005f;
}

static bool validLimits(float lower, float upper, float bound) {
  return (isnan(lower) && isnan(upper)) ||
         (-bound <= lower && lower <= 0.0f && 0.0f <= upper && upper <= bound && lower < upper);
}

bool RobotGeometry::setLimits(float minShoulder, float maxShoulder, float minElbow, float maxElbow) {
  if (!validLimits(minShoulder, maxShoulder, 360.0f) || !validLimits(minElbow, maxElbow, 180.0f)) {
    return false;
  }
  shoulderLimited = !isnan(minShoulder);
  elbowLimited = !isnan(minElbow);
  shoulderMin = minShoulder * DEG_TO_RAD;
  shoulderMax = maxShoulder * DEG_TO_RAD;
  elbowMin = minElbow * DEG_TO_RAD;
  elbowMax = maxElbow * DEG_TO_RAD;
  return true;
}

bool RobotGeometry::isPathReachable(float x0, float y0, float x1, float y1, float z1) const {
  if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
    return false;
  }
  if (!SCARA) {
    RobotGeometry target;
    return target.set(x1, y1, z1);
  }

  float minRadius = fabsf(link1 - link2) + 0.000001f;
  float maxRadius = referenceX;
  float radiusSquared = x1 * x1 + y1 * y1;
  if (z1 < Z_MIN || z1 > Z_MAX || (radiusSquared > maxRadius * maxRadius && !isStraightReference(x1, y1)) ||
      radiusSquared < minRadius * minRadius) {
    return false;
  }

  // The outer disk is convex, but a straight segment can cross the inner hole.
  float dx = x1 - x0;
  float dy = y1 - y0;
  float lengthSquared = dx * dx + dy * dy;
  if (lengthSquared == 0.0f) {
    return true;
  }
  float closest = constrain(-(x0 * dx + y0 * dy) / lengthSquared, 0.0f, 1.0f);
  float x = x0 + closest * dx;
  float y = y0 + closest * dy;
  return x * x + y * y >= minRadius * minRadius;
}

bool RobotGeometry::set(float x, float y, float z) {
  float radius = sqrtf(x * x + y * y);
  if (SCARA) {
    float minRadius = fabsf(link1 - link2);
    float maxRadius = referenceX;
    // Interpolation can round a sample just past an already validated boundary.
    if (!isfinite(radius) || !isfinite(z) || radius == 0.0f ||
        radius < minRadius - 0.001f || radius > maxRadius + 0.001f) {
      return false;
    }
    radius = constrain(radius, minRadius, maxRadius);

    // Both branches share the straight pose. Keep one branch for every
    // interpolation sample until the caller explicitly changes it there.
    const bool straight = isStraightReference(x, y);
    float shoulder = straight ? -HALF_PI : atan2f(y, x) - branch * lawOfCosines(radius, link1, link2) - HALF_PI;
    if (hasPrevious) {
      while (shoulder - low > PI) {
        shoulder -= TWO_PI;
      }
      while (shoulder - low < -PI) {
        shoulder += TWO_PI;
      }
    }
    const float relativeElbow = straight ? 0.0f : branch * (PI - lawOfCosines(link1, link2, radius));
    const float shoulderFromReference = shoulder + HALF_PI;
    const float tolerance = 0.000002f;
    if ((shoulderLimited && (shoulderFromReference < shoulderMin - tolerance ||
                            shoulderFromReference > shoulderMax + tolerance)) ||
        (elbowLimited && (relativeElbow < elbowMin - tolerance || relativeElbow > elbowMax + tolerance))) {
      return false;
    }
    low = shoulder;
    elbow = relativeElbow;
    high = elbow + (33.0f / 62.0f) * low;
    rot = TWO_PI * z / LEAD;
    hasPrevious = true;
  } else {
    float distance = sqrtf(radius * radius + z * z);
    if (!isfinite(distance) || radius == 0.0f || distance > 360.0f) {
      return false;
    }
    rot = asinf(x / radius);
    high = 2.0f * acosf(distance / 360.0f);
    float elevation = asinf(radius / distance);
    low = (z > 0.0f ? elevation : PI - elevation) - high * 0.5f;
    high += low;
  }
  return isfinite(low) && isfinite(high) && isfinite(rot);
}

void RobotGeometry::reset() {
  hasPrevious = false;
  branch = -1;
}

float RobotGeometry::getShoulderRad() const {
  return low + HALF_PI;
}
