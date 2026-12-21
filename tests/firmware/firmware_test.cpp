#include <cassert>
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "robotArm.ino"

static bool simulateFlag = false, simulateAll = false, zTriggered = false;
static bool replayElbow = false;
static int retryShift = 0;
static int edgeMin = -330, edgeMax = 390;

static void tick(unsigned long us = 1000) {
  clockUs += us;
  if (simulateFlag) {
    long angle = scan.active() ? stepperLower.getPosition() : 0;
    pins[Y_MIN_PIN] = angle >= edgeMin && angle <= edgeMax;
  }
  if (simulateAll) {
    long angle = scan.active() && scan.elbow ? stepperHigher.getPosition() : 0;
    if (replayElbow && scan.active() && scan.elbow) {
      if (scan.secondPass) angle -= retryShift;
      pins[X_MIN_PIN] = angle >= -629 && angle <= 775;
    } else {
      pins[X_MIN_PIN] = angle >= -710 && angle <= 750;
    }
    if (scan.active() && scan.withZ) {
      zTriggered = stepperRotate.getPosition() >= 400;
    } else if (positionKnown && interpolator.getPosmm().zmm < -0.5f) {
      zTriggered = false;
    }
    pins[Z_MIN_PIN] = zTriggered;
  }
  loop();
}

static std::string run(const std::string& wire) {
  Serial.in += wire;
  for (int i = 0; i < 500000; i++) {
    tick();
    if (!scan.active() && !Serial.available() && queue.isEmpty() && !path.active && !servo_motor.attached() &&
        interpolator.isFinished() && steppersOnTarget() && !dwellMs && homeIndex == 3) {
      return Serial.take();
    }
  }
  assert(false && "command failed to settle");
  return "";
}

static void testParser() {
  for (const char* line : {"G1 X", "G1 X1 X0", "G1 Y0 F5 F0", "M3 X50", "M665 T0",
                           "G92 X5", "G4", "G1 F10", "G1 Xnan", "M669 X153", "M18 B1",
                           "M400 T4", "G0 E11", "G1 X1Y2", "G4 TinF", "M333", "X 201"}) {
    assert(!command.processMessage(line));
  }
  Serial.take();
  assert(command.processMessage("  G1 X150.00 Y-10.25 F5 B1 ; move"));
  assert(command.getCmd().valueY == -10.25f);
  assert(command.processMessage("M665"));
  assert(command.processMessage("OFF"));
  assert(run(std::string(100, 'Z') + "\rM17\r").find("rs") != String::npos);
  assert(run("M18\r") == "OFF\n");
}

static void testSwitch() {
  Endstop axis(90, 91, 92, 93, HIGH, 4, 2000);
  axis.start(true);
  for (int i = 0; i < 2; ++i) {
    clockUs += 2000;
    assert(axis.update() == Endstop::RUNNING);
  }
  assert(pulses[92] == 2);
  pins[90] = HIGH;
  for (int i = 0; i < 7; ++i) {
    clockUs += 2000;
    assert(axis.update() == Endstop::RUNNING);
  }
  assert(pulses[92] == 6 && pins[91] == LOW);
  clockUs += 2000;
  assert(axis.update() == Endstop::FAILED); // stuck high after backoff
  pins[90] = LOW;
  clockUs += 2000;
  assert(axis.update() == Endstop::COMPLETE);
  axis.start(false);
  clockUs += HOME_TIMEOUT_MS * 1000UL;
  assert(axis.update() == Endstop::FAILED); // never reached
}

static void testMotion() {
  pins[Y_MIN_PIN] = HIGH;
  assert(run("M119\rM400\r") == "ENDSTOP X0 Y1 Z0\nDONE M400\n");
  pins[Y_MIN_PIN] = LOW;
  assert(run("M119\rM400\r") == "ENDSTOP X0 Y0 Z0\nDONE M400\n");
  assert(!motionEnabled && !positionKnown && !servo_motor.attached());
  assert(run("G28\rM400\r").find("ERR G28") == 0);
  auto init = run("M18\rM674 Z-83\rG92\rM17\rM400\r");
  assert(positionKnown && motionEnabled && init.find("DONE M400") != String::npos);
  assert(pulses[X_STEP_PIN] == 0 && pulses[Y_STEP_PIN] == 0 && pulses[Z_STEP_PIN] == 0);
  Serial.in = "M3\rM400\r";
  tick();
  assert(servo_motor.attached() && servo_motor.angle == 85);
  tick(299000);
  assert(Serial.take().empty() && servo_motor.attached());
  tick();
  assert(!servo_motor.attached() && Serial.take() == "DONE M400\n");

  Serial.in = "M5\rM400\rOFF\r";
  tick();
  assert(servo_motor.attached() && servo_motor.angle == 65);
  tick();
  tick();
  assert(!servo_motor.attached() && !motionEnabled && !positionKnown && Serial.take() == "OFF\n");
  assert(run("G4 T10\rM400\rM18\r") == "OFF\n");
  run("M665 X-180 Y180 Z-170 E170\rM674 Z-83\rG92\rM17\r");
  Serial.in = "G1 X100 Y100 F50 B1\rM400\r";
  tick();
  tick();
  assert(path.active && geometry.getBranch() == -1 && Serial.take().empty());
  assert(run("OFF\r") == "OFF\n");
  assert(!path.active && pulses[X_STEP_PIN] == 0 && !motionEnabled);

  run("M665 X-1 Y1\rM674 Z-83\rG92\rM17\r");
  auto failed = run("G1 X140 Y100 F50 B1\rM3\rM400\r");
  assert(failed.find("ERR SCARA path") == 0 && failed.find("DONE") == String::npos);
  assert(geometry.getBranch() == -1 && servo_motor.angle == 65 && pulses[X_STEP_PIN] == 0);
  run("M18\rM665\rM674 Z-83\rG92\rM17\r");
  auto moved = run("G1 X200 Y60 Z-5 F50 B1\rM114\rM400\r");
  assert(moved.find("POS X200.000 Y60.000 Z-5.000 B1") == 0);
  assert(moved.find("DONE M400") != String::npos);
  assert(pulses[Z_STEP_PIN] == 2000 && stepperRotate.getPosition() == -2000);
  assert(pins[Z_DIR_PIN] == HIGH); // downward, previously the negative direction lifted Z
  assert(pulses[Y_STEP_PIN] && pulses[X_STEP_PIN]);
  assert(run("G1 X210 B-1\rM400\r").find("ERR SCARA branch") == 0);
  run("M18\rM674 Z-83\rG92\rM17\r");
  assert(run("G1 X200 F1\rM400\r").find("ERR") == 0);
  run("M18\rM674 Z-83\rG92\rM17\r");
  Serial.in = "G1 X250 Y10 F50\rM400\r";
  for (int i = 0; i < 100; ++i) tick();
  assert(!interpolator.isFinished());
  assert(run("OFF\r") == "OFF\n");
  int oldPulses = pulses[X_STEP_PIN] + pulses[Y_STEP_PIN];
  for (int i = 0; i < 500; ++i) tick();
  assert(oldPulses == pulses[X_STEP_PIN] + pulses[Y_STEP_PIN]);
  assert(!motionEnabled && !positionKnown);

  // Both ends are within 179.65 degrees. Halfway through the 1 mm leg
  // the elbow reaches 179.673 and the move must be refused *before* a step.
  run("M18\rM665 Z-180 E179.65\rM674 Z-83\rG92\rM17\r");
  assert(run("G1 X0.5 Y8.05 F50 B1\rM400\r") == "DONE M400\n");
  oldPulses = pulses[X_STEP_PIN] + pulses[Y_STEP_PIN];
  assert(run("G1 X-0.5 F50\rM400\r").find("ERR SCARA path") == 0);
  assert(oldPulses == pulses[X_STEP_PIN] + pulses[Y_STEP_PIN]);
  assert(positionKnown && motionEnabled && run("M114\r").find("POS X0.500") == 0);
}

static void testShoulderScan() {
  run("M18\r");
  pins[Y_MIN_PIN] = HIGH;
  assert(run("M670 X0 Y0\r").find("ERR") == 0);
  Cmd cmd = {'M', 670, 0, 0, NAN, 0, NAN, 0, false, NAN, 1};
  run("M18\r");
  simulateFlag = true;
  auto zBefore = pulses[Z_STEP_PIN];
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(scan.active());
  assert(run("M400\r").find("SHOME 330 390") == 0);
  assert(positionKnown && motionEnabled && scan.target == 0);
  run("M18\r");
  cmd.num = 671;
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(run("M400\r").find("SHOME 330 390") == 0);
  assert(scan.pos == 30 && positionKnown && motionEnabled);
  run("M18\r");
  edgeMin = -391; edgeMax = 330;
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(run("M400\r").find("SHOME 391 330") == 0);
  assert(scan.pos == -31 && positionKnown && motionEnabled);
  run("M18\r");
  edgeMin = -530; edgeMax = 190;
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(run("M400\r").find("ERR") == 0 && !motionEnabled && !positionKnown);
  run("M18\r");
  edgeMin = -330; edgeMax = 390;
  cmd.num = 670;
  cmd.valueX = 330; cmd.valueY = 390;
  edgeMin += 31; edgeMax += 31;
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(run("M400\r").find("SHOME 299 421") == 0);
  assert(scan.target == 31 && positionKnown && motionEnabled);
  run("M18\r");
  edgeMax += 8;
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(run("M400\r") == "ERR JOINT_EDGES Y 299 429 330 390\n");
  assert(!motionEnabled && !positionKnown);
  run("M18\r");
  lowerZ = -83;
  startShoulderScan(cmd);
  for (int i=0; i<100; ++i) tick();
  assert(scan.active());
  assert(run("OFF\r") == "OFF\n" && !scan.active() && !motionEnabled && !positionKnown);
  simulateFlag = false;
  pins[Y_MIN_PIN] = HIGH;
  lowerZ = -83;
  startShoulderScan(cmd);
  assert(run("M400\r").find("ERR") == 0 && !motionEnabled && !positionKnown);
  assert(stepperLower.getPosition() == 560 && pulses[Z_STEP_PIN] == zBefore);
}

static void testZFaults() {
  Cmd cmd = {'M', 673, 0, 0, NAN, 0, NAN, 0, false, NAN, 1};
  pins[X_MIN_PIN] = pins[Y_MIN_PIN] = HIGH;
  for (int mode = 0; mode < 3; ++mode) {
    run("M18\rM674 Z-83\r");
    pins[Z_MIN_PIN] = mode == 0;
    auto before = pulses[Z_STEP_PIN];
    auto x = pulses[X_STEP_PIN], y = pulses[Y_STEP_PIN];
    startShoulderScan(cmd);
    if (mode == 2) {
      for (int i=0; i<5000 && scan.pos < 400 && scan.active(); ++i) tick();
      assert(scan.pos == 400);
      pins[Z_MIN_PIN] = HIGH;
    }
    assert(run("M400\r").find("ERR") == 0);
    assert(!scan.active() && !motionEnabled && !positionKnown);
    assert(pulses[X_STEP_PIN] == x && pulses[Y_STEP_PIN] == y);
    assert(pulses[Z_STEP_PIN] - before == (mode == 0 ? 0 : mode == 1 ? 800 : 600));
  }
}

static void testEdgeReturnLimits() {
  for (bool elbow : {false, true}) {
    const int limit = elbow ? 160 : 40;
    const int first = elbow ? 34 : 6;
    for (int sign : {-1, 1}) {
      for (int steps : {first - 1, first, 40, limit, limit + 1}) {
        run("M18\r");
        scan = ShoulderScan();
        scan.startRotation(elbow);
        scan.phase = sign > 0 ? ShoulderScan::ENTER_PLUS : ShoulderScan::ENTER_MINUS;
        scan.turn = scan.pos = sign * (elbow ? 740 : 350);
        scan.plus = elbow ? 700 : 330;
        stepperHigher.setPosition(elbow ? scan.pos : lroundf(scan.pos * (31.0f / 36.0f)));
        stepperLower.setPosition(elbow ? 0 : scan.pos);
        setStepperEnable(true);
        const auto entering = scan.phase;
        for (int i = 0; i < 200 && scan.phase == entering; ++i) {
          pins[elbow ? X_MIN_PIN : Y_MIN_PIN] = abs(scan.pos - scan.turn) >= steps;
          clockUs += 16000;
          updateShoulderScan();
        }
        auto report = Serial.take();
        if (steps < first || steps > limit) {
          assert(!scan.active() && !motionEnabled && !positionKnown);
          assert(report.find(steps < first ? "ERR Optical edge too early" :
                              "ERR Optical edge missing on return") != std::string::npos);
          if (elbow) {
            auto line = std::string(sign > 0 ? "EFAIL + " : "EFAIL - ");
            assert(report.find(line + std::to_string(min(steps, limit))) == 0);
          }
        } else {
          assert(scan.phase == (sign > 0 ? ShoulderScan::LEAVE_MINUS : ShoulderScan::RETURN_ZERO));
          assert((sign > 0 ? scan.plus : scan.minus) == (elbow ? 740 : 350) - steps);
          if (elbow) assert(report.find("ERETURN ") == 0);
        }
        stopSteppers();
      }
    }
  }
}

static void testElbowClearance() {
  for (int sign : {-1, 1}) {
    for (int exit : {995, 996}) {
      run("M18\r");
      scan = ShoulderScan();
      scan.startRotation(true);
      scan.phase = sign > 0 ? ShoulderScan::LEAVE_PLUS : ShoulderScan::LEAVE_MINUS;
      scan.pos = sign * exit;
      stepperHigher.setPosition(scan.pos);
      setStepperEnable(true);
      pins[X_MIN_PIN] = LOW;
      int before = pulses[X_STEP_PIN];
      for (int i=0; i<60 && scan.active() && scan.phase != ShoulderScan::ENTER_PLUS &&
           scan.phase != ShoulderScan::ENTER_MINUS; ++i) tick(6000);
      assert(pulses[X_STEP_PIN] - before == 1035 - exit);
      assert(stepperHigher.getPosition() == sign * 1035);
      assert(scan.active() == (exit == 995));
      auto report = Serial.take();
      assert(report.find("EEXIT " + std::to_string(sign * exit)) == 0);
      assert(report.find(exit == 995 ? "ETURN " : "ERR Joint edge outside search range") != std::string::npos);
      stopSteppers();
    }
  }
}

static void checkSegments() {
  float first, second, x0, y0, x1, y1;
  int branch;
  while (std::cin >> first >> second >> branch >> x0 >> y0 >> x1 >> y1) {
    RobotGeometry planned;
    assert(planned.setLengths(first, second));
    assert(planned.setLimits(-360, 360, -180, 180));
    planned.setBranch(branch);
    bool valid = planned.isPathReachable(x0, y0, x1, y1, 0) && planned.set(x0, y0, 0);
    float peak = fabsf(planned.getShoulderRad());
    float parts[RobotGeometry::maxChecks];
    const unsigned int count = planned.pathChecks(x0, y0, x1, y1, parts);
    assert(count >= 1 && count <= RobotGeometry::maxChecks && parts[count - 1] == 1);
    for (unsigned int i = 0; valid && i < count; ++i) {
      const float t = parts[i];
      assert(t > 0 && t <= 1 && (!i || parts[i - 1] <= t));
      valid = planned.set(t == 1 ? x1 : x0 + (x1 - x0) * t, t == 1 ? y1 : y0 + (y1 - y0) * t, 0);
      peak = max(peak, fabsf(planned.getShoulderRad()));
    }
    if (valid) std::cout << std::setprecision(9) << peak << ' ' << planned.getShoulderRad() << '\n';
    else std::cout << "blocked\n";
  }
}

static void testMotorTrim() {
  run("M18\rM665\rM674 Z-83\r");
  int x = pulses[X_STEP_PIN], y = pulses[Y_STEP_PIN], z = pulses[Z_STEP_PIN];
  Cmd cmd = {'M', 676, -1, NAN, NAN, 0, NAN, 0, true, NAN, 1};
  cmdMotorTrim(cmd);
  run("M400\r");
  assert(motionEnabled && !positionKnown && pulses[X_STEP_PIN] == x + 1);
  int ex = pulses[X_ENABLE_PIN], ey = pulses[Y_ENABLE_PIN], ez = pulses[Z_ENABLE_PIN];
  cmd.valueX = NAN;
  cmd.valueY = 16;
  cmdMotorTrim(cmd);
  run("M400\rG92\rM17\r");
  assert(positionKnown && motionEnabled && !trimState.active);
  assert(pulses[X_ENABLE_PIN] == ex && pulses[Y_ENABLE_PIN] == ey && pulses[Z_ENABLE_PIN] == ez);
  assert(pulses[X_STEP_PIN] == x + 1 && pulses[Y_STEP_PIN] == y + 16 && pulses[Z_STEP_PIN] == z);
  cmd.valueT = 1;
  cmd.valueY = NAN;
  cmd.valueZ = -1;
  cmdMotorTrim(cmd);
  run("M400\r");
  assert(pulses[Z_STEP_PIN] == z + 1);
  cmd.valueZ = NAN;
  cmd.valueX = -16;
  cmdMotorTrim(cmd);
  tick(6000);
  assert(pulses[X_STEP_PIN] == x + 2);
  run("M18\r");
  assert(!trimState.active && !motionEnabled && !positionKnown);
  tick(6000);
  assert(pulses[X_STEP_PIN] == x + 2);
  run("M674 Z-83\r");
  cmd.valueT = 0;
  cmd.valueX = 17;
  cmdMotorTrim(cmd);
  assert(batchFailed && !motionEnabled);
  run("M18\r");
}

int main(int argc, char** argv) {
  setup();
  Serial.take();
  if (argc > 1 && std::string(argv[1]) == "geometry") {
    checkSegments();
    return 0;
  }
  if (argc > 1) {
    replayElbow = std::string(argv[1]) == "replay";
    if (replayElbow) retryShift = std::stoi(argv[2]);
    simulateAll = replayElbow || std::string(argv[1]) == "all";
    simulateFlag = simulateAll || std::string(argv[1]) == "flag";
    // Bridge for the Python transport and planner integration tests.
#ifdef _WIN32
    // Preserve the sketch's literal CR terminator before the bridge newline.
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string wire;
    while (std::getline(std::cin, wire))
      std::cout << run(wire) << "#\n" << std::flush;
    return 0;
  }
  testParser();
  testSwitch();
  testMotion();
  testShoulderScan();
  testZFaults();
  testEdgeReturnLimits();
  testElbowClearance();
  testMotorTrim();
}
