#include <Arduino.h>
#include <Servo.h>
#include <math.h>
#include "config.h"
#include "pinout.h"
#if USE_UNO
#include "pinout_uno.h"
#endif
#include "robotGeometry.h"
#include "interpolation.h"
#include "fanControl.h"
#include "RampsStepper.h"
#include "queue.h"
#include "command.h"
#include "byj_gripper.h"
#include "endstop.h"

RampsStepper stepperHigher(X_STEP_PIN, X_DIR_PIN, X_ENABLE_PIN, INVERSE_X_STEPPER);
RampsStepper stepperLower(Y_STEP_PIN, Y_DIR_PIN, Y_ENABLE_PIN, INVERSE_Y_STEPPER);
RampsStepper stepperRotate(Z_STEP_PIN, Z_DIR_PIN, Z_ENABLE_PIN, INVERSE_Z_STEPPER);
#if RAIL
RampsStepper stepperExtruder(E_STEP_PIN, E_DIR_PIN, E_ENABLE_PIN, INVERSE_E0_STEPPER);
#endif

Endstop endstopX(X_MIN_PIN, X_DIR_PIN, X_STEP_PIN, X_ENABLE_PIN, X_MIN_INPUT, X_HOME_STEPS, HOME_DWELL);
Endstop endstopY(Y_MIN_PIN, Y_DIR_PIN, Y_STEP_PIN, Y_ENABLE_PIN, Y_MIN_INPUT, Y_HOME_STEPS, HOME_DWELL);
Endstop endstopZ(Z_MIN_PIN, Z_DIR_PIN, Z_STEP_PIN, Z_ENABLE_PIN, Z_MIN_INPUT, Z_HOME_STEPS, HOME_DWELL);
#if GRIPPER == 0
BYJ_Gripper byj_gripper(BYJ_PIN_0, BYJ_PIN_1, BYJ_PIN_2, BYJ_PIN_3, BYJ_GRIP_STEPS);
#endif
Servo servo_motor;
FanControl fan(FAN_PIN, FAN_DELAY);

RobotGeometry geometry;
Interpolation interpolator;
Queue<Cmd> queue(QUEUE_SIZE);
Command command;

const bool hasEndstops = HOME_X_STEPPER || HOME_Y_STEPPER || HOME_Z_STEPPER;
const int angle_offset = 0;
bool positionKnown = false;
bool motionEnabled = false;
RampsStepper* jogAxis = nullptr;
unsigned long dwellStarted = 0;
unsigned long dwellMs = 0;

void setStepperEnable(bool enable) {
  stepperRotate.enable(enable);
  stepperLower.enable(enable);
  stepperHigher.enable(enable);
#if RAIL
  stepperExtruder.enable(enable);
#endif
  fan.enable(enable);
  motionEnabled = enable;
}

bool steppersOnTarget() {
#if RAIL
  if (!stepperExtruder.isOnPosition()) {
    return false;
  }
#endif
  return stepperRotate.isOnPosition() && stepperLower.isOnPosition() && stepperHigher.isOnPosition();
}

bool setReference() {
  const Point reference = {SCARA ? geometry.getReferenceX() : (float)INITIAL_X, INITIAL_Y, INITIAL_Z, INITIAL_E0};
  geometry.reset();
  if (!geometry.isPathReachable(reference.xmm, reference.ymm, reference.xmm, reference.ymm, reference.zmm) ||
      !geometry.set(reference.xmm, reference.ymm, reference.zmm)) {
    SERIALX.println(F("ERR Invalid configured reference"));
    return false;
  }
  interpolator.setCurrentPos(reference);
  stepperHigher.setPositionRad(geometry.getHighRad());
  stepperLower.setPositionRad(geometry.getLowRad());
  stepperRotate.setPositionRad(geometry.getRotRad());
#if RAIL
  stepperExtruder.setPosition(lroundf(reference.emm * STEPS_PER_MM_RAIL));
#endif
  return true;
}

void stopSteppers() {
  setStepperEnable(false);
  // Cancel old targets too, so the idle completion barrier can run after OFF.
  stepperRotate.setPosition(stepperRotate.getPosition());
  stepperLower.setPosition(stepperLower.getPosition());
  stepperHigher.setPosition(stepperHigher.getPosition());
#if RAIL
  stepperExtruder.setPosition(stepperExtruder.getPosition());
#endif
  jogAxis = nullptr;
  positionKnown = false;
  interpolator.setCurrentPos(interpolator.getPosmm());
  queue.clear();
  dwellMs = 0;
}

void homeSequence() {
  if (!hasEndstops) {
    SERIALX.println(F("ERR G28 requires endstops. Set the reference with G92."));
    return;
  }

  stopSteppers();
#if USE_UNO
  if (HOME_Y_STEPPER && HOME_X_STEPPER) {
    while (!endstopY.state() || !endstopX.state()) {
      endstopY.oneStepToEndstop(!INVERSE_Y_STEPPER);
      endstopX.oneStepToEndstop(!INVERSE_X_STEPPER);
    }
    endstopY.homeOffset(!INVERSE_Y_STEPPER);
    endstopX.homeOffset(!INVERSE_X_STEPPER);
  } else {
    setStepperEnable(true);
    endstopY.homeOffset(!INVERSE_Y_STEPPER);
    endstopX.homeOffset(!INVERSE_X_STEPPER);
  }
#else
  if (HOME_Y_STEPPER) {
    endstopY.home(!INVERSE_Y_STEPPER);
  }
  if (HOME_X_STEPPER) {
    endstopX.home(!INVERSE_X_STEPPER);
  }
#endif
  if (HOME_Z_STEPPER) {
    endstopZ.home(INVERSE_Z_STEPPER);
  }
  setStepperEnable(false);
  positionKnown = setReference();
  if (positionKnown) {
    SERIALX.println(F("HOMING COMPLETE"));
  }
}

void setup() {
  SERIALX.begin(BAUD);
  pinMode(HEATER_0_PIN, OUTPUT);
  pinMode(HEATER_1_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(Q_ENABLE_PIN, HIGH);
  pinMode(Q_ENABLE_PIN, OUTPUT);
#if !RAIL
  digitalWrite(E_ENABLE_PIN, HIGH);
  pinMode(E_ENABLE_PIN, OUTPUT);
#endif
  pinMode(MOTOR_IN1, OUTPUT);
  pinMode(MOTOR_IN2, OUTPUT);
  digitalWrite(MOTOR_IN1, LOW);
  digitalWrite(MOTOR_IN2, LOW);
#if GRIPPER == 1
  digitalWrite(SERVO_PIN, LOW);
  pinMode(SERVO_PIN, OUTPUT);
#endif

  const int stepsPerRev = STEPS_PER_REV * MICROSTEPS;
  if (SCARA) {
    stepperHigher.setReductionRatio((62.0 / 16.0) * (62.0 / 33.0), stepsPerRev);
    stepperLower.setReductionRatio(72.0 / 16.0, stepsPerRev);
    stepperRotate.setReductionRatio(1.0, stepsPerRev);
  } else {
    stepperHigher.setReductionRatio(32.0 / 9.0, stepsPerRev);
    stepperLower.setReductionRatio(32.0 / 9.0, stepsPerRev);
    stepperRotate.setReductionRatio(32.0 / 9.0, stepsPerRev);
  }

  setStepperEnable(false);
  setReference(); // Initialize the software counters without issuing any STEP pulses.
  if (HOME_ON_BOOT && hasEndstops) {
    homeSequence();
  } else {
    SERIALX.println(F("Set the arm to its reference pose, then send G92 and M17."));
    SERIALX.println(F("Axis test: X 200 / X -200, Y or Z. OFF releases all axes."));
  }
  SERIALX.println(F("started"));
}

void cmdMove(const Cmd& cmd) {
  if (!motionEnabled || !positionKnown) {
    SERIALX.println(F("ERR Reference and M17 required for G0/G1"));
    return;
  }

  // Resolve omitted coordinates at execution time, after earlier moves finish.
  const Point current = interpolator.getPosmm();
  const Point target = {
    isnan(cmd.valueX) ? current.xmm : cmd.valueX,
    isnan(cmd.valueY) ? current.ymm : cmd.valueY,
    isnan(cmd.valueZ) ? current.zmm : cmd.valueZ,
    !RAIL || isnan(cmd.valueE) ? current.emm : cmd.valueE
  };

  if (cmd.valueF < 0 || !geometry.isPathReachable(current.xmm, current.ymm, target.xmm, target.ymm, target.zmm) ||
      (RAIL && (target.emm < 0 || target.emm > RAIL_LENGTH))) {
    SERIALX.println(F("ERR Move outside limits or invalid feed"));
    return;
  }
  RobotGeometry planned = geometry;
  if (!isnan(cmd.valueB)) {
    if (!SCARA || (cmd.valueB != -1.0f && cmd.valueB != 1.0f)) {
      SERIALX.println(F("ERR SCARA branch must be B-1 or B1"));
      return;
    }
    if (cmd.valueB != geometry.getBranch()) {
      if (!geometry.isStraightReference(current.xmm, current.ymm) ||
          fabsf(geometry.getShoulderRad()) >= 0.00001f || fabsf(geometry.getElbowRad()) >= 0.00001f) {
        SERIALX.println(F("ERR SCARA branch change requires straight reference XY"));
        return;
      }
      planned.setBranch((int)cmd.valueB);
    }
  }
  if (planned.hasLimits()) {
    const float dx = target.xmm - current.xmm;
    const float dy = target.ymm - current.ymm;
    const float dz = target.zmm - current.zmm;
    const unsigned int samples = max(1U, (unsigned int)ceilf(hypotf(dx, dy)));
    for (unsigned int step = 1; step <= samples; ++step) {
      const float part = (float)step / samples;
      if (!planned.set(current.xmm + dx * part, current.ymm + dy * part, current.zmm + dz * part)) {
        SERIALX.println(F("ERR SCARA path exceeds joint limits"));
        return;
      }
    }
  }
  geometry.setBranch(planned.getBranch());
  interpolator.setInterpolation(target, cmd.valueF);
}

void reportPosition() {
  if (!positionKnown) {
    SERIALX.println(F("POS UNKNOWN"));
    return;
  }
  const Point point = interpolator.getPosmm();
  SERIALX.print(F("POS X"));
  SERIALX.print(point.xmm, 3);
  SERIALX.print(F(" Y"));
  SERIALX.print(point.ymm, 3);
  SERIALX.print(F(" Z"));
  SERIALX.print(point.zmm, 3);
#if SCARA
  SERIALX.print(F(" B"));
  SERIALX.print(geometry.getBranch());
  SERIALX.print(F(" SHOULDER "));
  SERIALX.print(geometry.getShoulderRad() * RAD_TO_DEG, 2);
  SERIALX.print(F(" ELBOW "));
  SERIALX.print(geometry.getElbowRad() * RAD_TO_DEG, 2);
#endif
  SERIALX.println();
}

void cmdGripper(Cmd& cmd, bool close) {
#if GRIPPER == 0
  if (close) {
    byj_gripper.cmdOn(cmd);
  } else {
    byj_gripper.cmdOff(cmd);
  }
#elif GRIPPER == 1
  int angle = close ? SERVO_GRIP_DEGREE : SERVO_UNGRIP_DEGREE;
  if (cmd.hasT) {
    const int low = min((int)SERVO_GRIP_DEGREE, (int)SERVO_UNGRIP_DEGREE);
    const int high = max((int)SERVO_GRIP_DEGREE, (int)SERVO_UNGRIP_DEGREE);
    if (cmd.valueT < low || cmd.valueT > high) {
      SERIALX.println(F("ERR Servo angle outside calibrated limits"));
      return;
    }
    angle = lroundf(cmd.valueT);
  }
  digitalWrite(MOTOR_IN1, close ? HIGH : LOW);
  digitalWrite(MOTOR_IN2, LOW);
  servo_motor.write(angle - angle_offset);
  servo_motor.attach(SERVO_PIN);
  delay(300);
  servo_motor.detach();
  digitalWrite(SERVO_PIN, LOW);
#endif
}

void cmdJog(const Cmd& cmd) {
  if (USE_UNO || motionEnabled) {
    SERIALX.println(F("ERR Axis test on RAMPS requires normal motion off (M18)"));
    return;
  }
  if (jogAxis && !jogAxis->isOnPosition()) {
    SERIALX.println(F("ERR Axis test busy"));
    return;
  }

  RampsStepper* axis = &stepperRotate;
  if (cmd.id == 'X') {
    axis = &stepperHigher;
  } else if (cmd.id == 'Y') {
    axis = &stepperLower;
  }
  if (jogAxis != axis) {
    if (jogAxis) {
      jogAxis->disable();
    }
    jogAxis = axis;
    jogAxis->enable();
  }
  positionKnown = false;
  jogAxis->stepRelative(cmd.num);
}

void executeCommand(Cmd cmd) {
  if (cmd.id == 'G') {
    switch (cmd.num) {
      case 0:
      case 1:
        cmdMove(cmd);
        return;
      case 4:
        if (cmd.valueT < 0 || cmd.valueT >= 2147483.0f) {
          printErr();
        } else {
          dwellMs = cmd.valueT * 1000.0f;
          dwellStarted = millis();
        }
        return;
      case 28:
        homeSequence();
        return;
      case 92:
        if (motionEnabled || jogAxis) {
          SERIALX.println(F("ERR Send M18 before setting the reference"));
        } else if (!isnan(cmd.valueX) || !isnan(cmd.valueY) || !isnan(cmd.valueZ) || !isnan(cmd.valueE) || !isnan(cmd.valueB)) {
          SERIALX.println(F("ERR Use bare G92 for the configured reference"));
        } else {
          positionKnown = setReference();
          if (positionKnown) {
            SERIALX.println(F("Reference set. Send M17 to enable axes."));
          }
        }
        return;
    }
  } else if (cmd.id == 'M') {
    switch (cmd.num) {
      case 3: cmdGripper(cmd, true); return;
      case 5: cmdGripper(cmd, false); return;
      case 17:
        if (positionKnown && !jogAxis) {
          setStepperEnable(true);
        } else {
          SERIALX.println(F("ERR Release axes with M18 and set the reference with G92"));
        }
        return;
      case 106: fan.enable(true); return;
      case 107: fan.enable(false); return;
      case 114: reportPosition(); return;
      case 115:
#if SCARA && GRIPPER == 1 && !RAIL
        SERIALX.println(F("CAP SCARA_BRANCH"));
        SERIALX.println(F("CAP SCARA_LIMITS"));
        SERIALX.println(F("CAP SCARA_GEOMETRY_CONFIG"));
        SERIALX.print(F("CAP SCARA_GEOMETRY "));
        SERIALX.print(geometry.getLink1(), 3);
        SERIALX.print(' ');
        SERIALX.println(geometry.getLink2(), 3);
        SERIALX.print(F("CAP SG90 "));
        SERIALX.print((int)SERVO_GRIP_DEGREE);
        SERIALX.print(' ');
        SERIALX.println((int)SERVO_UNGRIP_DEGREE);
        SERIALX.println(F("DONE M115 SCARA-USB/1"));
#else
        SERIALX.println(F("ERR SCARA-USB/1 requires SCARA, servo gripper and no rail"));
#endif
        return;
      case 400:
        // Queue dispatch waits for interpolation, physical STEP targets and dwell.
        SERIALX.println(F("DONE M400"));
        return;
      case 665:
        if (!SCARA || motionEnabled || jogAxis) {
          SERIALX.println(F("ERR Set SCARA joint limits with axes disabled"));
        } else if (!geometry.setLimits(cmd.valueX, cmd.valueY, cmd.valueZ, cmd.valueE)) {
          SERIALX.println(F("ERR Joint limits must be ordered ranges including zero"));
        }
        return;
      case 669:
        if (!SCARA || motionEnabled || jogAxis) {
          SERIALX.println(F("ERR Set SCARA link lengths with axes disabled"));
        } else if (!geometry.setLengths(cmd.valueX, cmd.valueY)) {
          SERIALX.println(F("ERR Use M669 X<link1> Y<link2> in mm (0.001..9999)"));
        } else {
          positionKnown = false;
        }
        return;
    }
  }
  SERIALX.print(F("// Unknown Cmd "));
  SERIALX.print(cmd.id);
  SERIALX.println(cmd.num);
  printFault();
}

void updateMotion() {
  stepperRotate.update(SCARA ? SCARA_Z_STEP_INTERVAL_US : STEPPERDELAY + 20);
  stepperLower.update(STEPPERDELAY + 20);
  stepperHigher.update(STEPPERDELAY + 20);
#if RAIL
  stepperExtruder.update();
#endif
  if (!steppersOnTarget() || !interpolator.updateActualPosition()) {
    return;
  }

  Point point = interpolator.getPosmm();
  if (!geometry.set(point.xmm, point.ymm, point.zmm)) {
    stopSteppers();
    SERIALX.println(F("ERR Invalid inverse kinematics. Axes released."));
    return;
  }
  stepperRotate.stepToPositionRad(geometry.getRotRad());
  stepperLower.stepToPositionRad(geometry.getLowRad());
  stepperHigher.stepToPositionRad(geometry.getHighRad());
#if RAIL
  stepperExtruder.stepToPosition(lroundf(point.emm * STEPS_PER_MM_RAIL));
#endif
}

void loop() {
  if (command.handleGcode()) {
    const Cmd cmd = command.getCmd();
    if (cmd.id == 'M' && cmd.num == 18) {
      stopSteppers();
      SERIALX.println(F("OFF"));
    } else if (cmd.id == 'X' || cmd.id == 'Y' || cmd.id == 'Z') {
      cmdJog(cmd);
    } else if (queue.push(cmd)) {
      printOk();
    } else {
      SERIALX.println(F("ERR Command queue full"));
    }
  }

  if (jogAxis && !jogAxis->isOnPosition()) {
    jogAxis->update(JOG_INTERVAL_US);
    if (jogAxis->isOnPosition()) {
      SERIALX.println(F("OK Axis test complete"));
    }
  }
  if (motionEnabled) {
    updateMotion();
  }
  if (!queue.isEmpty() && interpolator.isFinished() && steppersOnTarget() && millis() - dwellStarted >= dwellMs) {
    dwellMs = 0;
    executeCommand(queue.pop());
  }

  fan.update();
  digitalWrite(LED_PIN, millis() % 500 < 250 ? HIGH : LOW);
}
