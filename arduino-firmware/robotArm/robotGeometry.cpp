#include "robotGeometry.h"
#include "config.h"
#include <Arduino.h>
#include <math.h>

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

unsigned int RobotGeometry::pathChecks(float x0, float y0, float x1, float y1, float (&parts)[maxChecks]) const {
  const float dx = x1 - x0, dy = y1 - y0;
  const float length = hypotf(dx, dy);
  unsigned int count = 0;
  if (SCARA && hasLimits() && length > 0) {
    // Same construction as scara_geometry._critical_points. Project onto
    // the path and its normal. Elbow angle depends only on base distance.
    const float along = (x0 * dx + y0 * dy) / length;
    const float across = (y0 * dx - x0 * dy) / length;
    const auto insert = [&](float distance) {
      if (distance <= 0 || distance >= length) return;
      const float part = distance / length;
      unsigned int i = count++;
      while (i && parts[i - 1] > part) {
        parts[i] = parts[i - 1];
        --i;
      }
      parts[i] = part;
    };
    insert(-along);
    // At a stationary shoulder the second link is normal to the path.
    // Intersect both possible elbow lines with the first link's circle.
    if (shoulderLimited) {
      for (int sign = -1; sign <= 1; sign += 2) {
        const float side = across + sign * link2;
        if (fabsf(side) > link1) continue;
        const float projection = sqrtf((link1 - side) * (link1 + side));
        insert(projection - along);
        insert(-projection - along);
      }
    }
  }
  parts[count++] = 1.0f;
  return count;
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
    // Unwrap the polar direction. On a segment outside the inner hole this
    // turns by less than pi, even when the shoulder itself turns further.
    float direction = atan2f(y, x);
    if (hasPrevious) {
      while (direction - polar > PI) direction -= TWO_PI;
      while (direction - polar < -PI) direction += TWO_PI;
    }
    // Four times the triangle area. Factoring avoids cancellation close to
    // either boundary, where acos on a rounded cosine loses precision.
    const float area4 = sqrtf((maxRadius - radius) * (maxRadius + radius) *
                             (radius - minRadius) * (radius + minRadius));
    const float shoulderFromReference = direction - branch *
        atan2f(area4, radius * radius + (link1 - link2) * (link1 + link2));
    const float relativeElbow = branch * atan2f(area4, radius * radius - link1 * link1 - link2 * link2);
    const float tolerance = 0.000002f;
    if ((shoulderLimited && (shoulderFromReference < shoulderMin - tolerance ||
                            shoulderFromReference > shoulderMax + tolerance)) ||
        (elbowLimited && (relativeElbow < elbowMin - tolerance || relativeElbow > elbowMax + tolerance))) {
      return false;
    }
    polar = direction;
    low = shoulderFromReference - HALF_PI;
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

// Forward kinematics for direct STEP moves. Near extension, converting a
// rounded Cartesian endpoint back through IK can lose several microsteps.
bool RobotGeometry::setMotorPose(float s, float e, float height, float &x, float &y) {
  if (fabsf(e) >= PI || (shoulderLimited && (s < shoulderMin || s > shoulderMax)) ||
      (elbowLimited && (e < elbowMin || e > elbowMax))) return false;
  const float a = link1 + link2 * cosf(e), b = link2 * sinf(e);
  x = a * cosf(s) - b * sinf(s);
  y = a * sinf(s) + b * cosf(s);
  polar = s + atan2f(b, a);
  hasPrevious = true;
  low = s - HALF_PI;
  elbow = e;
  high = e + (33.0f / 62.0f) * low;
  rot = TWO_PI * height / LEAD;
  if (e != 0) branch = e > 0 ? 1 : -1;
  return true;
}
