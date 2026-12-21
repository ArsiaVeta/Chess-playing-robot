#ifndef ROBOTGEOMETRY_H_
#define ROBOTGEOMETRY_H_

class RobotGeometry {
public:
  RobotGeometry();
  bool setLengths(float first, float second);
  float getLink1() const { return link1; }
  float getLink2() const { return link2; }
  float getReferenceX() const { return referenceX; }
  bool isStraightReference(float x, float y) const;
  bool isPathReachable(float x0, float y0, float x1, float y1, float z1) const;
  // Up to one elbow extremum, four shoulder candidates and the endpoint.
  static const unsigned int maxChecks = 6;
  unsigned int pathChecks(float x0, float y0, float x1, float y1, float (&parts)[maxChecks]) const;
  bool set(float x, float y, float z);
  bool setMotorPose(float shoulderAngle, float elbowAngle, float height, float &x, float &y);
  void reset();
  bool setLimits(float minShoulder, float maxShoulder, float minElbow, float maxElbow);
  bool hasLimits() const { return shoulderLimited || elbowLimited; }
  bool allowsElbowScan(float span) const {
    return !elbowLimited || (elbowMin <= -span && elbowMax >= span);
  }
  bool allowsShoulderScan(float span) const {
    return !shoulderLimited || (shoulderMin <= -span && shoulderMax >= span);
  }
  int getBranch() const { return branch; }
  void setBranch(int value) { branch = value; }
  float getShoulderRad() const;
  float getElbowRad() const { return elbow; }
  float getRotRad() const { return rot; }
  float getLowRad() const { return low; }
  float getHighRad() const { return high; }

private:
  float link1;
  float link2;
  float referenceX;
  bool hasPrevious = false;
  float polar = 0;
  int branch = -1;
  float rot = 0;
  float low = 0;
  float high = 0;
  float elbow = 0;
  bool shoulderLimited = false;
  bool elbowLimited = false;
  float shoulderMin = 0;
  float shoulderMax = 0;
  float elbowMin = 0;
  float elbowMax = 0;
};

#endif
