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
#include "shoulder_home.h"
ShoulderScan scan;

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
float lowerZ = NAN;  // M674 explicitly arms the top-zero coordinate convention
bool motionEnabled = false;
// One contiguous run of manual STEP offsets, relative to a fixed pose.
struct MotorTrim {
  bool active = false;
  int offsets[3] = {};
  float shoulder, elbow, z;
};
MotorTrim trimState;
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
  float parts[RobotGeometry::maxChecks];
  unsigned int samples;
  unsigned int step;
  bool active = false;
};
PathCheck path;

void stopSteppers();

void rejectCommand(const __FlashStringHelper* error) {
  if (scan.active()) stopSteppers();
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
  trimState = MotorTrim();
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
  trimState = MotorTrim();
  scan.phase = ShoulderScan::IDLE;
  lowerZ = NAN;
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

  if ((SCARA && (isnan(lowerZ) || target.zmm < lowerZ || target.zmm > 0)) ||
      (cmd.valueF != 0 && (cmd.valueF < 5 || cmd.valueF > 250)) ||
      !geometry.isPathReachable(current.xmm, current.ymm, target.xmm, target.ymm, target.zmm) ||
      (RAIL && (target.emm < 0 || target.emm > RAIL_LENGTH))) {
    rejectCommand(F("ERR Move outside limits or invalid feed"));
    return;
  }
  trimState = MotorTrim();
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
  // Check one extremum per loop so a long move cannot delay OFF. Commit the
  // branch only when the entire segment has passed the joint checks.
  path.start = current;
  path.target = target;
  path.speed = cmd.valueF;
  path.samples = path.planned.pathChecks(current.xmm, current.ymm, target.xmm, target.ymm, path.parts);
  path.step = 0;
  path.active = true;
}

void checkPathSample() {
  Point point = path.target;
  const float part = path.parts[path.step++];
  if (path.step < path.samples) {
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

// M670 X<minus distance> Y<plus distance>. Both zero teaches from the
// manually aligned pose. Only the checked desktop protocol may start a scan.
void startShoulderScan(Cmd cmd) {
  // M671 has no parameters and never uses a learned offset.
  // M675: T0 use learned edges, T1 teach at the manual zero,
  // T2 include upper Z, T3 repeat ZXY at Z-1, T4 repeat XY at Z0, T5 repeat Y at Z0.
  const bool calibrated = cmd.num == 675;
  if (calibrated) {
    if (!cmd.hasT || !(cmd.valueT >= 0 && cmd.valueT <= 5) || cmd.valueT != (int)cmd.valueT) {
      rejectCommand(F("ERR Invalid reference mode"));
      return;
    }
    const float edges[] = {cmd.valueX, cmd.valueY, cmd.valueZ, cmd.valueE};
    for (float v : edges) {
      if (!(v >= 0 && v <= 1023) || v != (int)v) {
        rejectCommand(F("ERR Invalid joint calibration"));
        return;
      }
    }
    if (((cmd.valueX || cmd.valueY) && !ShoulderScan::validElbow(cmd.valueX, cmd.valueY)) ||
        ((cmd.valueZ || cmd.valueE) && !ShoulderScan::valid(cmd.valueZ, cmd.valueE)) ||
        (cmd.valueT == 1 && (cmd.valueX || cmd.valueY || cmd.valueZ || cmd.valueE))) {
      rejectCommand(F("ERR Invalid joint widths"));
      return;
    }
  }
  const bool repeat = calibrated && cmd.valueT >= 3;
  const bool onlyShoulder = calibrated && cmd.valueT == 5;
  const bool pair = (calibrated && !onlyShoulder) || cmd.num == 672 || cmd.num == 673;
  const bool withZ = cmd.num == 673 || (calibrated && (cmd.valueT == 2 || cmd.valueT == 3));
  const bool center = cmd.num == 671 || pair || (onlyShoulder && !cmd.valueE);
  if (onlyShoulder) {
    if (cmd.valueX || cmd.valueY) {
      rejectCommand(F("ERR Unexpected elbow edges"));
      return;
    }
    cmd.valueX = cmd.valueZ;
    cmd.valueY = cmd.valueE;
  }
  if (repeat) {
    const Point at = interpolator.getPosmm();
    // setReference() resets Z to zero. Without a Z search we must already be there.
    if (!positionKnown || !motionEnabled || !geometry.isStraightReference(at.xmm, at.ymm) ||
        fabsf(at.zmm - (withZ ? -1.0f : 0.0f)) > 0.0005f || !steppersOnTarget()) {
      rejectCommand(F("ERR Expected straight reference at scan height"));
      return;
    }
  }
  if (pair && (!geometry.allowsElbowScan(20 * DEG_TO_RAD) || digitalRead(X_MIN_PIN) != HIGH)) {
    rejectCommand(F("ERR Check elbow limits and X-MIN flag"));
    return;
  }
  if (withZ && (LEAD != 8.0 || lowerZ > -2 ||
                digitalRead(Z_MIN_PIN) != LOW)) {
    rejectCommand(F("ERR Check Z coordinate and clear Z-MIN"));
    return;
  }
  if (center && !calibrated) cmd.valueX = cmd.valueY = 0;
  if (!SCARA || USE_UNO || RAIL || MICROSTEPS != 16 || STEPS_PER_REV != 200 ||
      isnan(lowerZ) || !cmd.sequence || (!repeat && ((motionEnabled && !trimState.active) || positionKnown)) || jogAxis || hasEndstops ||
      (!calibrated && (
      !(cmd.valueX >= 0 && cmd.valueX <= 548 && cmd.valueY >= 0 && cmd.valueY <= 548) ||
      cmd.valueX != (int)cmd.valueX || cmd.valueY != (int)cmd.valueY ||
      ((cmd.valueX || cmd.valueY) && !ShoulderScan::valid(cmd.valueX, cmd.valueY))))) {
    rejectCommand(F("ERR Invalid shoulder scan or state"));
    return;
  }
  if (!geometry.allowsShoulderScan((center ? 18 : cmd.valueX ? 16 : 14) * DEG_TO_RAD) ||
      digitalRead(Y_MIN_PIN) != HIGH) {
    rejectCommand(F("ERR Check shoulder limits and Y-MIN flag"));
    return;
  }
  trimState = MotorTrim();
  scan = ShoulderScan();
  scan.center = center;
  scan.savedMinus = cmd.valueX;
  scan.savedPlus = cmd.valueY;
  scan.teaching = calibrated && cmd.valueT == 1;
  scan.repeat = repeat;
  if (calibrated) {
    scan.shoulderMinus = cmd.valueZ;
    scan.shoulderPlus = cmd.valueE;
  }
  scan.pair = pair;
  scan.withZ = withZ;
  positionKnown = false;
  scan.startRotation(pair);
  if (withZ) {
    stepperRotate.setPosition(0);
    scan.phase = ShoulderScan::Z_SEEK;
  }
  stepperLower.setPosition(0);
  stepperHigher.setPosition(0);
  setStepperEnable(true);
}

// Upper flag has a single usable edge. Positive Z goes up, 400 pulses/mm.
// Require a clear start, release on backoff and repeat the edge within 0.05 mm.
void updateZSearch() {
  if (millis() - scan.started >= 8000UL || !digitalRead(X_MIN_PIN) || !digitalRead(Y_MIN_PIN)) {
    rejectCommand(F("ERR Z timeout or joint flag lost"));
    return;
  }
  stepperRotate.update(SCARA_Z_STEP_INTERVAL_US);
  if (!steppersOnTarget()) return;
  if (micros() - scan.last < (scan.phase == ShoulderScan::Z_FINE ? 4000UL : 1500UL)) return;
  scan.last = micros();
  bool covered = digitalRead(Z_MIN_PIN) == HIGH;
  int direction = 1;
  if (scan.phase == ShoulderScan::Z_BACK) {
    direction = -1;
    if (scan.pos <= scan.firstZ - 200) {
      if (covered) {
        rejectCommand(F("ERR Z-MIN failed to release"));
        return;
      }
      scan.phase = ShoulderScan::Z_FINE;
      return;
    }
  } else if (covered) {
    if (++scan.consecutive < 4) return;
    scan.consecutive = 0;
    if (scan.phase == ShoulderScan::Z_SEEK) {
      if (scan.pos < 80) {
        rejectCommand(F("ERR Start further below Z-MIN"));
        return;
      }
      scan.firstZ = scan.pos;
      scan.phase = ShoulderScan::Z_BACK;
    } else {
      if (abs(scan.pos - scan.firstZ) > 20) {
        rejectCommand(F("ERR Z edge not repeatable"));
        return;
      }
      SERIALX.println(F("ZHOME OK"));
      scan.startRotation(true);
    }
    return;
  }
  scan.consecutive = 0;
  scan.pos += direction;
  if (scan.pos > (scan.repeat ? 600 : 800) || (scan.phase == ShoulderScan::Z_FINE && scan.pos > scan.firstZ + 20)) {
    rejectCommand(F("ERR Z-MIN not found within search range"));
    return;
  }
  stepperRotate.stepToPosition(scan.pos);
}

void updateShoulderScan() {
  if (scan.phase == ShoulderScan::Z_SEEK || scan.phase == ShoulderScan::Z_BACK ||
      scan.phase == ShoulderScan::Z_FINE) {
    updateZSearch();
    return;
  }
  if ((scan.withZ && !digitalRead(Z_MIN_PIN)) ||
      (scan.pair && !digitalRead(scan.elbow ? Y_MIN_PIN : X_MIN_PIN))) {
    rejectCommand(F("ERR Stationary axis lost optical reference"));
    return;
  }
  if (millis() - scan.started >= (scan.elbow ? 27000UL : 22000UL)) {
    rejectCommand(F("ERR Joint scan timeout"));
    return;
  }
  stepperLower.update();
  stepperHigher.update();
  if (!steppersOnTarget()) return;
  const bool fine = scan.phase == ShoulderScan::ENTER_PLUS || scan.phase == ShoulderScan::ENTER_MINUS;
  if (micros() - scan.last < (fine ? 15000UL : 5000UL)) return;
  scan.last = micros();
  const bool covered = digitalRead(scan.elbow ? X_MIN_PIN : Y_MIN_PIN) == HIGH;
  // Hold position while confirming each transition. Do not count pulses
  // during debounce or the measured edge would depend on approach speed.
  const bool leaving = scan.phase == ShoulderScan::LEAVE_PLUS || scan.phase == ShoulderScan::LEAVE_MINUS;
  if ((fine && covered) || (leaving && !covered)) {
    if (++scan.consecutive < 3) return;
  }
  scan.consecutive = 0;
  int direction = 1;
  switch (scan.phase) {
    case ShoulderScan::LEAVE_PLUS:
    case ShoulderScan::LEAVE_MINUS:
      direction = scan.phase == ShoulderScan::LEAVE_PLUS ? 1 : -1;
      if (!covered) {
        if (scan.elbow) {
          SERIALX.print(F("EEXIT "));
          SERIALX.println(stepperHigher.getPosition());
        }
        scan.turn = scan.pos + direction * (scan.elbow ? 40 : 12);
        scan.phase = direction > 0 ? ShoulderScan::CLEAR_PLUS : ShoulderScan::CLEAR_MINUS;
      }
      break;
    case ShoulderScan::CLEAR_PLUS:
    case ShoulderScan::CLEAR_MINUS:
      direction = scan.phase == ShoulderScan::CLEAR_PLUS ? 1 : -1;
      if (covered) {
        rejectCommand(F("ERR Unstable optical signal outside flag"));
        return;
      }
      if (scan.pos == scan.turn) {
        if (scan.elbow) {
          SERIALX.print(F("ETURN "));
          SERIALX.println(stepperHigher.getPosition());
        }
        scan.phase = direction > 0 ? ShoulderScan::ENTER_PLUS : ShoulderScan::ENTER_MINUS;
        return;
      }
      break;
    case ShoulderScan::ENTER_PLUS:
    case ShoulderScan::ENTER_MINUS: {
      direction = scan.phase == ShoulderScan::ENTER_PLUS ? -1 : 1;
      // Sample only after the STEP pulses have been issued. Keep the
      // early edge tolerance at six pulses relative to the exit point.
      const int returned = abs((scan.elbow ? stepperHigher.getPosition() :
                                stepperLower.getPosition()) - scan.turn);
      const int limit = scan.elbow ? 160 : 40;
      const bool early = covered && returned < (scan.elbow ? 34 : 6);
      if (scan.elbow && (early || (!covered && returned >= limit))) {
        SERIALX.print(direction < 0 ? F("EFAIL + ") : F("EFAIL - "));
        SERIALX.println(returned);
      }
      if (early) {
        rejectCommand(F("ERR Optical edge too early"));
        return;
      }
      if (!covered && returned >= limit) {
        rejectCommand(F("ERR Optical edge missing on return"));
        return;
      }
      if (covered) {
        if (scan.elbow) {
          SERIALX.print(direction < 0 ? F("ERETURN + ") : F("ERETURN - "));
          SERIALX.println(returned);
        }
        if (direction < 0) {
          scan.plus = scan.pos;
          scan.phase = ShoulderScan::LEAVE_MINUS;
        } else {
          scan.minus = -scan.pos;
          int widthError = scan.plus + scan.minus - scan.savedPlus - scan.savedMinus;
          // Midpoint of the two inward edges minus the learned midpoint.
          scan.target = (scan.plus - scan.minus - scan.savedPlus + scan.savedMinus) / 2;
          if (!(scan.elbow ? ShoulderScan::validElbow(scan.minus, scan.plus) : ShoulderScan::valid(scan.minus, scan.plus)) ||
              (scan.savedPlus && (abs(widthError) > (scan.elbow ? 80 : 4) ||
                                  abs(scan.target) > (scan.elbow ? 129 : 80)))) {
            // Stop first. Report rejected edges on the error line, never as
            // an EHOME/SHOME success or as data after the terminal error.
            rejectCommand(nullptr);
            SERIALX.print(scan.elbow ? F("ERR JOINT_EDGES X ") : F("ERR JOINT_EDGES Y "));
            SERIALX.print(scan.minus);
            SERIALX.print(' ');
            SERIALX.print(scan.plus);
            SERIALX.print(' ');
            SERIALX.print(scan.savedMinus);
            SERIALX.print(' ');
            SERIALX.println(scan.savedPlus);
            return;
          }
          if (scan.elbow && scan.savedPlus && !scan.teaching) {
            if (scan.secondPass) {
              if (abs(scan.target - scan.firstTarget) > 4) {
                rejectCommand(nullptr);
                SERIALX.print(F("ERR ELBOW_REPEAT "));
                SERIALX.print(scan.firstTarget);
                SERIALX.print(' ');
                SERIALX.println(scan.target);
                return;
              }
            } else if (abs(widthError) > 7) {
              // Both scans must measure offsets from the same motor origin.
              scan.firstTarget = scan.target;
              scan.target = 0;
              scan.retryPending = true;
              SERIALX.print(F("ERETRY "));
              SERIALX.print(widthError);
              SERIALX.print(' ');
              SERIALX.println(scan.firstTarget);
            }
          }
          if (scan.center && !scan.savedPlus) {
            // Round a half pulse toward the negative edge regardless of start.
            scan.target = (scan.plus + scan.minus) / 2 - scan.minus;
            if (abs(scan.target) > (scan.elbow ? 258 : 160)) {
              rejectCommand(F("ERR Start within 4 degrees of flag center"));
              return;
            }
          } else if (!scan.savedPlus) {
            scan.target = 0;
          }
          if (scan.teaching) scan.target = 0;
          scan.phase = ShoulderScan::RETURN_ZERO;
        }
        return;
      }
      break;
    }
    case ShoulderScan::RETURN_ZERO:
      if (!covered || scan.pos > scan.target) {
        rejectCommand(F("ERR Lost joint flag"));
        return;
      }
      if (scan.pos == scan.target) {
        if (scan.retryPending) {
          scan.retryPending = false;
          scan.secondPass = true;
          scan.startRotation(true);
          return;
        }
        const int left = scan.minus, right = scan.plus;
        if (scan.elbow) {
          SERIALX.print(F("EHOME "));
          SERIALX.print(left);
          SERIALX.print(' ');
          SERIALX.println(right);
          // Keep the motor energized at the elbow midpoint. Shoulder
          // compensation is relative to this position, not the initial one.
          stepperHigher.setPosition(0);
          scan.savedMinus = scan.shoulderMinus;
          scan.savedPlus = scan.shoulderPlus;
          scan.startRotation(false);
          return;
        }
        if (!setReference()) return;
        positionKnown = true;
        scan.phase = ShoulderScan::IDLE;
        SERIALX.print(F("SHOME "));
        SERIALX.print(left);
        SERIALX.print(' ');
        SERIALX.println(right);
        return;
      }
      break;
    default: return;
  }
  scan.pos += direction;
  if (abs(scan.pos) > (scan.elbow ? 1035 : 560)) {
    rejectCommand(F("ERR Joint edge outside search range"));
    return;
  }
  if (scan.elbow) {
    stepperHigher.stepToPosition(scan.pos);
    return;
  }
  stepperLower.stepToPosition(scan.pos);
  stepperHigher.stepToPosition(lroundf(scan.pos * (31.0f / 36.0f)));
}

// T0 is a bounded pre-reference adjustment. T1 tracks the calibrated pose.
// Always hold the other drivers, including while entering optical training.
void cmdMotorTrim(const Cmd &cmd) {
  const bool tracked = positionKnown && motionEnabled;
  if (!SCARA || RAIL || USE_UNO || hasEndstops || MICROSTEPS != 16 || STEPS_PER_REV != 200 ||
      LEAD != 8 || !cmd.sequence || !cmd.hasT || isnan(lowerZ) || jogAxis ||
      (tracked ? cmd.valueT != 1 : cmd.valueT != 0 || positionKnown || (motionEnabled && !trimState.active)) ||
      (!isnan(cmd.valueX) + !isnan(cmd.valueY) + !isnan(cmd.valueZ)) != 1) {
    rejectCommand(F("ERR Invalid motor trim state"));
    return;
  }
  const int axis = !isnan(cmd.valueX) ? 0 : !isnan(cmd.valueY) ? 1 : 2;
  const float amount = axis == 0 ? cmd.valueX : axis == 1 ? cmd.valueY : cmd.valueZ;
  if (!(fabsf(amount) >= 1 && fabsf(amount) <= 16) || (int)amount != amount) {
    rejectCommand(F("ERR Motor trim requires 1..16 pulses"));
    return;
  }
  MotorTrim next = trimState;
  if (!next.active) {
    next.active = true;
    next.shoulder = geometry.getShoulderRad();
    next.elbow = geometry.getElbowRad();
    next.z = interpolator.getPosmm().zmm;
  }
  next.offsets[axis] += (int)amount;
  if (abs(next.offsets[axis]) > (tracked ? 3200 : 64)) {
    rejectCommand(F("ERR Motor trim range"));
    return;
  }
  if (tracked) {
    const float dy = next.offsets[1] * (TWO_PI / 14400.0f);
    const float dx = next.offsets[0] * (TWO_PI * 16 * 33 / (3200.0f * 62 * 62));
    const float e = next.elbow + dx - dy * (33.0f / 62.0f);
    Point target = interpolator.getPosmm();
    target.zmm = next.z + next.offsets[2] / 400.0f;
    if (target.zmm < lowerZ || target.zmm > 0 ||
        (geometry.getElbowRad() * e < 0 && fabsf(e) > 1e-6f && fabsf(geometry.getElbowRad()) > 1e-6f) ||
        !geometry.setMotorPose(next.shoulder + dy, e, target.zmm, target.xmm, target.ymm)) {
      rejectCommand(F("ERR Motor trim outside limits"));
      return;
    }
    interpolator.setCurrentPos(target);
  } else {
    if ((axis == 2 && amount > 0 && (amount > 1 || digitalRead(Z_MIN_PIN))) ||
        !geometry.allowsElbowScan(4 * DEG_TO_RAD) || !geometry.allowsShoulderScan(4 * DEG_TO_RAD)) {
      rejectCommand(F("ERR Check pre-reference trim limits"));
      return;
    }
    if (!motionEnabled) setStepperEnable(true);
  }
  trimState = next;
  RampsStepper *motor = axis == 0 ? &stepperHigher : axis == 1 ? &stepperLower : &stepperRotate;
  motor->stepRelative((int)amount);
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
        if (SCARA && isnan(lowerZ)) {
          rejectCommand(F("ERR Send M674 Z<lower limit> before setting top zero"));
          return;
        }
        if ((motionEnabled && !(trimState.active && !positionKnown)) || jogAxis) {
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
      case 119:
        // Raw levels only. An unplugged INPUT_PULLUP can also read HIGH.
        SERIALX.print(F("ENDSTOP X"));
        SERIALX.print(digitalRead(X_MIN_PIN));
        SERIALX.print(F(" Y"));
        SERIALX.print(digitalRead(Y_MIN_PIN));
        SERIALX.print(F(" Z"));
        SERIALX.println(digitalRead(Z_MIN_PIN));
        return;
      case 115:
#if SCARA && GRIPPER == 1 && !RAIL
        SERIALX.println(F("CAP SCARA_Z_POSITIVE_V1"));
        SERIALX.println(F("CAP SCARA_BRANCH"));
        SERIALX.println(F("CAP SCARA_ENDSTOPS"));
#if !USE_UNO && MICROSTEPS == 16 && STEPS_PER_REV == 200
        SERIALX.println(F("CAP SCARA_SHOULDER_V1"));
        SERIALX.println(F("CAP SCARA_CENTER_V1"));
        SERIALX.println(F("CAP SCARA_PAIR_V1"));
        SERIALX.println(F("CAP SCARA_REHOME_V1"));
        SERIALX.println(F("CAP SCARA_REPEAT_JOINTS_V1"));
        SERIALX.println(F("CAP SCARA_TRIM_V1"));
        SERIALX.println(F("CAP SCARA_EDGE_REPORT_V1"));
        SERIALX.println(F("CAP SCARA_ELBOW_REPEAT_V1"));
        SERIALX.println(F("CAP SCARA_ELBOW_40_160"));
        if (LEAD == 8.0) SERIALX.println(F("CAP SCARA_Z_TOP_V1"));
#endif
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
      case 676: cmdMotorTrim(cmd); return;
      case 674:
        if (!SCARA || jogAxis || !(cmd.valueZ >= Z_MIN && cmd.valueZ < 0) ||
            (positionKnown && interpolator.getPosmm().zmm < cmd.valueZ)) {
          rejectCommand(F("ERR Invalid lower Z limit"));
        } else {
          lowerZ = cmd.valueZ;
        }
        return;
      case 670:
      case 675:
      case 672:
      case 673:
      case 671: startShoulderScan(cmd); return;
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
    } else if (scan.active() && !(cmd.id == 'M' && cmd.num == 400)) {
      rejectCommand(F("ERR Optical scan interrupted"));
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
  if (scan.active()) {
    updateShoulderScan();
  } else if (homeIndex < 3) {
    updateHome();
  } else if (path.active) {
    checkPathSample();
  } else if (trimState.active) {
    stepperHigher.update(JOG_INTERVAL_US);
    stepperLower.update(JOG_INTERVAL_US);
    stepperRotate.update(JOG_INTERVAL_US);
  } else if (motionEnabled) {
    updateMotion();
  }
#if GRIPPER == 1
  if (servo_motor.attached() && millis() - servoStarted >= 300UL) {
    finishServo();
  }
#endif
  if (dwellMs && millis() - dwellStarted >= dwellMs) dwellMs = 0;
  if (!queue.isEmpty() && !scan.active() && homeIndex == 3 && !path.active && !servo_motor.attached() &&
      interpolator.isFinished() && steppersOnTarget() && !dwellMs) {
    executeCommand(queue.pop());
  }

  fan.update();
  digitalWrite(LED_PIN, millis() % 500 < 250 ? HIGH : LOW);
}
