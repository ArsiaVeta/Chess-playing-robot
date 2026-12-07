#ifndef ROBOTGEOMETRY_H_
#define ROBOTGEOMETRY_H_

class RobotGeometry {
public:
  static bool isPathReachable(float x0, float y0, float x1, float y1, float z1);
  bool set(float x, float y, float z);
  void reset();
  float getRotRad() const { return rot; }
  float getLowRad() const { return low; }
  float getHighRad() const { return high; }

private:
  bool hasPrevious = false;
  float rot;
  float low;
  float high;
};

#endif
