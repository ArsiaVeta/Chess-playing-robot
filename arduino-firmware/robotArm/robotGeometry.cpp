#include "robotGeometry.h"
#include "config.h"
#include <Arduino.h>
#include <math.h>

static float lawOfCosines(float a, float b, float c) {
  float cosine = (a * a + b * b - c * c) / (2.0f * a * b);
  return acosf(constrain(cosine, -1.0f, 1.0f));
}

bool RobotGeometry::isPathReachable(float x0, float y0, float x1, float y1, float z1) {
  if (!isfinite(x1) || !isfinite(y1) || !isfinite(z1)) {
    return false;
  }
  if (!SCARA) {
    RobotGeometry target;
    return target.set(x1, y1, z1);
  }

  float minRadius = fabsf(L1 - L2);
  float maxRadius = L1 + L2;
  float radiusSquared = x1 * x1 + y1 * y1;
  if (z1 < Z_MIN || z1 > Z_MAX || radiusSquared > maxRadius * maxRadius ||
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
    float minRadius = fabsf(L1 - L2);
    float maxRadius = L1 + L2;
    // Interpolation can round a sample just past an already validated boundary.
    if (!isfinite(radius) || !isfinite(z) || radius == 0.0f ||
        radius < minRadius - 0.001f || radius > maxRadius + 0.001f) {
      return false;
    }
    radius = constrain(radius, minRadius, maxRadius);

    // Keep the branch used at the configured reference position. Switching
    // elbows when X changes sign can instantly change the motor targets.
    float shoulder = atan2f(y, x) + lawOfCosines(radius, L1, L2) - HALF_PI;
    if (hasPrevious) {
      while (shoulder - low > PI) {
        shoulder -= TWO_PI;
      }
      while (shoulder - low < -PI) {
        shoulder += TWO_PI;
      }
    }
    low = shoulder;
    high = lawOfCosines(L1, L2, radius) - PI + (33.0f / 62.0f) * low;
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
}
