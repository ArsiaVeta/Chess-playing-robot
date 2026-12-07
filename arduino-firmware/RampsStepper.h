#ifndef RAMPSSTEPPER_H_
#define RAMPSSTEPPER_H_


class RampsStepper {
public:
  RampsStepper(int aStepPin, int aDirPin, int aEnablePin, bool aInverse);
  void enable(bool value = true);
  void disable();
  
  bool isOnPosition() const;
  long getPosition() const;
  void setPosition(long value);
  void stepToPosition(long value);
  void stepRelative(long value);
  
  float getPositionRad() const;
  void setPositionRad(float rad);
  void stepToPositionRad(float rad);
  void stepRelativeRad(float rad);
  
  void update(unsigned int intervalUs = 60);
  
  void setReductionRatio(float gearRatio, int stepsPerRev);
private:
  long stepperStepTargetPosition;
  long stepperStepPosition;
  unsigned long lastStepAt;
  bool enabled;
    
  int stepPin;
  int dirPin;
  int enablePin; 
  bool inverse;  
  
  float radToStepFactor;
};

#endif
