#ifndef ENDSTOP_H_
#define ENDSTOP_H_

class Endstop {
public:
  enum Result { RUNNING, COMPLETE, FAILED };
  Endstop(int pin, int dir, int step, int enable, int active, int offset, int dwell);
  void start(bool direction);
  Result update();

private:
  bool triggered() const;
  int minPin, dirPin, stepPin, enablePin;
  int switchInput, stepOffset;
  unsigned int interval;
  unsigned long started, lastPulse;
  int remaining;
  unsigned int stable;
  bool seeking, towards;
};

#endif
