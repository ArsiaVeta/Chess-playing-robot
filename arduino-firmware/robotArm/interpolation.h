#ifndef INTERPOLATION_H_
#define INTERPOLATION_H_

struct Point {
  float xmm;
  float ymm;
  float zmm;
  float emm;
};

class Interpolation {
public:
  void setCurrentPos(Point point);
  void setInterpolation(Point destination, float speed);
  bool updateActualPosition();
  bool isFinished() const;
  Point getPosmm() const;

private:
  Point start;
  Point target;
  Point current;
  float timeFraction;
  float timeFactor;
  float progress;
  float maxProgressStep;
  unsigned long sampleTime;
};

#endif
