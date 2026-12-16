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
Queue<Cmd, QUEUE_SIZE> queue;
Command command;

const bool hasEndstops = HOME_X_STEPPER || HOME_Y_STEPPER || HOME_Z_STEPPER;
// Preserve the RAMPS order. A partial set of switches cannot establish XYZ.
Endstop* const homeAxes[] = {
  HOME_Y_STEPPER ? &endstopY : nullptr,
  HOME_X_STEPPER ? &endstopX : nullptr,
  HOME_Z_STEPPER ? &endstopZ : nullptr
};
const bool homeDirections[] = {!INVERSE_Y_STEPPER, !INVERSE_X_STEPPER, INVERSE_Z_STEPPER};
byte homeIndex = 3;
bool parallelX = false;
bool positionKnown = false;
bool motionEnabled = false;
RampsStepper* jogAxis = nullptr;
unsigned long dwellStarted = 0;
unsigned long dwellMs = 0;
bool batchFailed = false;
uint16_t barrierSequence = 0;
uint16_t lastSequence = 0;
#if GRIPPER == 1
unsigned long servoStarted = 0;
#endif

struct PathCheck {
  RobotGeometry planned;
  Point start;
  Point target;
  float speed;
  unsigned int samples;
  unsigned int step;
  bool active = false;
};
PathCheck path;

void rejectCommand(const __FlashStringHelper* error) {
  barrierSequence = 0;
  queue.clear();
  path.active = false;
  batchFailed = true;
  if (error) SERIALX.println(error);
}

void finishServo() {
#if GRIPPER == 1
  if (servo_motor.attached()) {
    servo_motor.detach();
    digitalWrite(SERVO_PIN, LOW);
  }
#endif
}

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
    rejectCommand(F("ERR Invalid configured reference"));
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
  barrierSequence = 0;
  lastSequence = 0;
  setStepperEnable(false);
  // Cancel old targets too, so the idle completion barrier can run after OFF.
  stepperRotate.setPosition(stepperRotate.getPosition());
  stepperLower.setPosition(stepperLower.getPosition());
  stepperHigher.setPosition(stepperHigher.getPosition());
#if RAIL
  stepperExtruder.setPosition(stepperExtruder.getPosition());
#endif
  jogAxis = nullptr;
  homeIndex = 3;
  parallelX = false;
  positionKnown = false;
  interpolator.setCurrentPos(interpolator.getPosmm());
  queue.clear();
  path.active = false;
  batchFailed = false;
  dwellMs = 0;
  finishServo();
}

void nextHomeAxis() {
  while (homeIndex < 3 && !homeAxes[homeIndex]) ++homeIndex;
  if (homeIndex < 3) {
    homeAxes[homeIndex]->start(homeDirections[homeIndex]);
    return;
  }
  setStepperEnable(false);
  if (HOME_X_STEPPER && HOME_Y_STEPPER && HOME_Z_STEPPER) {
    positionKnown = setReference();
    if (positionKnown) SERIALX.println(F("HOMING COMPLETE"));
  } else {
    SERIALX.println(F("HOMING PARTIAL. Check all axes and set G92 manually."));
  }
}

void homeSequence() {
  if (!hasEndstops) {
    rejectCommand(F("ERR G28 requires endstops. Set the reference with G92."));
    return;
  }
  // Clear targets but keep queued barriers. M18 cancels the entire operation.
  setStepperEnable(false);
  positionKnown = false;
  jogAxis = nullptr;
  homeIndex = 0;
  nextHomeAxis();
  parallelX = USE_UNO && HOME_X_STEPPER && HOME_Y_STEPPER;
  if (parallelX) endstopX.start(homeDirections[1]);
}

void updateHome() {
  Endstop::Result state = homeAxes[homeIndex]->update();
  Endstop::Result other = parallelX ? endstopX.update() : Endstop::COMPLETE;
  if (state == Endstop::FAILED || other == Endstop::FAILED) {
    stopSteppers();
    rejectCommand(F("ERR Homing timed out or switch stuck. Check switches and offsets."));
  } else if (state == Endstop::COMPLETE && other == Endstop::COMPLETE) {
    homeIndex += parallelX ? 2 : 1;
    parallelX = false;
    nextHomeAxis();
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
    rejectCommand(F("ERR Reference and M17 required for G0/G1"));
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

  if ((cmd.valueF != 0 && (cmd.valueF < 5 || cmd.valueF > 250)) ||
      !geometry.isPathReachable(current.xmm, current.ymm, target.xmm, target.ymm, target.zmm) ||
      (RAIL && (target.emm < 0 || target.emm > RAIL_LENGTH))) {
    rejectCommand(F("ERR Move outside limits or invalid feed"));
    return;
  }
  path.planned = geometry;
  if (!isnan(cmd.valueB)) {
    if (!SCARA || (cmd.valueB != -1.0f && cmd.valueB != 1.0f)) {
      rejectCommand(F("ERR SCARA branch must be B-1 or B1"));
      return;
    }
    if (cmd.valueB != geometry.getBranch()) {
      if (!geometry.isStraightReference(current.xmm, current.ymm) ||
          fabsf(geometry.getShoulderRad()) >= 0.00001f || fabsf(geometry.getElbowRad()) >= 0.00001f) {
        rejectCommand(F("ERR SCARA branch change requires straight reference XY"));
        return;
      }
      path.planned.setBranch((int)cmd.valueB);
    }
  }
  // Check one sample per loop so a long move cannot delay OFF. Commit the
  // branch only when the entire segment has passed the joint checks.
  path.start = current;
  path.target = target;
  path.speed = cmd.valueF;
  path.samples = path.planned.hasLimits()
      ? max(1U, (unsigned int)ceilf(hypotf(target.xmm - current.xmm, target.ymm - current.ymm)))
      : 1U;
  path.step = 0;
  path.active = true;
}

void checkPathSample() {
  Point point = path.target;
  if (++path.step < path.samples) {
    const float part = (float)path.step / path.samples;
    point.xmm = path.start.xmm + (path.target.xmm - path.start.xmm) * part;
    point.ymm = path.start.ymm + (path.target.ymm - path.start.ymm) * part;
    point.zmm = path.start.zmm + (path.target.zmm - path.start.zmm) * part;
  }
  if (!path.planned.set(point.xmm, point.ymm, point.zmm)) {
    rejectCommand(F("ERR SCARA path exceeds joint limits"));
  } else if (path.step == path.samples) {
    path.active = false;
    geometry.setBranch(path.planned.getBranch());
    interpolator.setInterpolation(path.target, path.speed);
  }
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
      rejectCommand(F("ERR Servo angle outside calibrated limits"));
      return;
    }
    angle = lroundf(cmd.valueT);
  }
  digitalWrite(MOTOR_IN1, close ? HIGH : LOW);
  digitalWrite(MOTOR_IN2, LOW);
  servo_motor.write(angle);
  servo_motor.attach(SERVO_PIN);
  if (!servo_motor.attached()) {
    rejectCommand(F("ERR Servo attach failed"));
    return;
  }
  servoStarted = millis();
#endif
}

void cmdJog(const Cmd& cmd) {
  if (USE_UNO || motionEnabled || homeIndex < 3 || servo_motor.attached() || dwellMs || !queue.isEmpty()) {
    rejectCommand(F("ERR Axis test on RAMPS requires normal motion off (M18)"));
    return;
  }
  if (jogAxis && !jogAxis->isOnPosition()) {
    rejectCommand(F("ERR Axis test busy"));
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
  if (cmd.id != 'M' || cmd.num != 400) barrierSequence = cmd.sequence;
  if (cmd.id == 'G') {
    switch (cmd.num) {
      case 0:
      case 1:
        cmdMove(cmd);
        return;
      case 4:
        if (cmd.valueT < 0 || cmd.valueT >= 2147483.0f) {
          rejectCommand(F("ERR Invalid dwell"));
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
          rejectCommand(F("ERR Send M18 before setting the reference"));
        } else if (!isnan(cmd.valueX) || !isnan(cmd.valueY) || !isnan(cmd.valueZ) || !isnan(cmd.valueE) || !isnan(cmd.valueB)) {
          rejectCommand(F("ERR Use bare G92 for the configured reference"));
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
          rejectCommand(F("ERR Release axes with M18 and set the reference with G92"));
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
        SERIALX.println(F("CAP SCARA_CRC16"));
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
        rejectCommand(F("ERR SCARA-USB/1 requires SCARA, servo gripper and no rail"));
#endif
        return;
      case 400:
        // Queue dispatch waits for interpolation, physical STEP targets and dwell.
        if (barrierSequence) {
          SERIALX.print(F("DONE M400 N"));
          SERIALX.println(barrierSequence);
          barrierSequence = 0;
        } else {
          SERIALX.println(F("DONE M400"));
        }
        return;
      case 665:
        if (!SCARA || motionEnabled || jogAxis) {
          rejectCommand(F("ERR Set SCARA joint limits with axes disabled"));
        } else if (!geometry.setLimits(cmd.valueX, cmd.valueY, cmd.valueZ, cmd.valueE)) {
          rejectCommand(F("ERR Joint limits must be ordered ranges including zero"));
        }
        return;
      case 669:
        if (!SCARA || motionEnabled || jogAxis) {
          rejectCommand(F("ERR Set SCARA link lengths with axes disabled"));
        } else if (!geometry.setLengths(cmd.valueX, cmd.valueY)) {
          rejectCommand(F("ERR Use M669 X<link1> Y<link2> in mm (0.001..9999)"));
        } else {
          positionKnown = false;
        }
        return;
    }
  }
  SERIALX.print(F("// Unknown Cmd "));
  SERIALX.print(cmd.id);
  SERIALX.println(cmd.num);
  rejectCommand(F("ERR Unknown command"));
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
    rejectCommand(F("ERR Invalid inverse kinematics. Axes released."));
    return;
  }
  stepperRotate.stepToPositionRad(geometry.getRotRad());
  stepperLower.stepToPositionRad(geometry.getLowRad());
  stepperHigher.stepToPositionRad(geometry.getHighRad());
#if RAIL
  stepperExtruder.stepToPosition(lroundf(point.emm * STEPS_PER_MM_RAIL));
#endif
}

bool acceptSequence(const Cmd& cmd) {
  // A numbered session may still issue plain probes and barriers. M18 always
  // preempts the queue, including as the first command after a reconnect.
  if (!cmd.sequence) {
    return !lastSequence || (cmd.id == 'M' && (cmd.num == 115 || cmd.num == 400));
  }
  const uint16_t expected = lastSequence == 0xffff ? 1 : lastSequence + 1;
  if (lastSequence && cmd.sequence != expected) return false;
  lastSequence = cmd.sequence;
  return true;
}

void loop() {
  if (command.handleGcode()) {
    const Cmd cmd = command.getCmd();
    if (cmd.id == 'M' && cmd.num == 18) {
      stopSteppers();
      lastSequence = barrierSequence = cmd.sequence;
      SERIALX.println(F("OFF"));
    } else if (cmd.id == '?') {
      rejectCommand(nullptr); // The parser already reported the error.
    } else if (!acceptSequence(cmd)) {
      rejectCommand(F("ERR Invalid command sequence. Send M18"));
    } else if (batchFailed && !(cmd.id == 'M' && (cmd.num == 114 || cmd.num == 115))) {
      SERIALX.println(F("ERR Send M18 to clear failed command batch"));
    } else if (cmd.id == 'X' || cmd.id == 'Y' || cmd.id == 'Z') {
      barrierSequence = cmd.sequence;
      cmdJog(cmd);
    } else if (queue.push(cmd)) {
      printOk();
    } else {
      rejectCommand(F("ERR Command queue full"));
    }
  }

  if (jogAxis && !jogAxis->isOnPosition()) {
    jogAxis->update(JOG_INTERVAL_US);
    if (jogAxis->isOnPosition()) {
      SERIALX.println(F("OK Axis test complete"));
    }
  }
  if (homeIndex < 3) {
    updateHome();
  } else if (path.active) {
    checkPathSample();
  } else if (motionEnabled) {
    updateMotion();
  }
#if GRIPPER == 1
  if (servo_motor.attached() && millis() - servoStarted >= 300UL) {
    finishServo();
  }
#endif
  if (dwellMs && millis() - dwellStarted >= dwellMs) dwellMs = 0;
  if (!queue.isEmpty() && homeIndex == 3 && !path.active && !servo_motor.attached() &&
      interpolator.isFinished() && steppersOnTarget() && !dwellMs) {
    executeCommand(queue.pop());
  }

  fan.update();
  digitalWrite(LED_PIN, millis() % 500 < 250 ? HIGH : LOW);
}
