#include <cassert>
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "robotArm.ino"

static void tick(unsigned long us = 1000) {
  clockUs += us;
  loop();
}

static std::string run(const std::string& wire) {
  Serial.in += wire;
  for (int i = 0; i < 500000; i++) {
    tick();
    if (!Serial.available() && queue.isEmpty() && !path.active && !servo_motor.attached() &&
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
  assert(!motionEnabled && !positionKnown && !servo_motor.attached());
  assert(run("G28\rM400\r").find("ERR G28") == 0);
  auto init = run("M18\rG92\rM17\rM400\r");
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
  run("M665 X-180 Y180 Z-170 E170\rG92\rM17\r");
  Serial.in = "G1 X100 Y100 F50 B1\rM400\r";
  tick();
  tick();
  assert(path.active && geometry.getBranch() == -1 && Serial.take().empty());
  assert(run("OFF\r") == "OFF\n");
  assert(!path.active && pulses[X_STEP_PIN] == 0 && !motionEnabled);

  run("M665 X-1 Y1\rG92\rM17\r");
  auto failed = run("G1 X140 Y100 F50 B1\rM3\rM400\r");
  assert(failed.find("ERR SCARA path") == 0 && failed.find("DONE") == String::npos);
  assert(geometry.getBranch() == -1 && servo_motor.angle == 65 && pulses[X_STEP_PIN] == 0);
  run("M18\rM665\rG92\rM17\r");
  auto moved = run("G1 X200 Y60 Z-5 F50 B1\rM114\rM400\r");
  assert(moved.find("POS X200.000 Y60.000 Z-5.000 B1") == 0);
  assert(moved.find("DONE M400") != String::npos);
  assert(pulses[Z_STEP_PIN] == 2000 && stepperRotate.getPosition() == -2000);
  assert(pulses[Y_STEP_PIN] && pulses[X_STEP_PIN]);
  assert(run("G1 X210 B-1\rM400\r").find("ERR SCARA branch") == 0);
  run("M18\rG92\rM17\r");
  assert(run("G1 X200 F1\rM400\r").find("ERR") == 0);
  run("M18\rG92\rM17\r");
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
  run("M18\rM665 Z-180 E179.65\rG92\rM17\r");
  assert(run("G1 X0.5 Y8.05 F50 B1\rM400\r") == "DONE M400\n");
  oldPulses = pulses[X_STEP_PIN] + pulses[Y_STEP_PIN];
  assert(run("G1 X-0.5 F50\rM400\r").find("ERR SCARA path") == 0);
  assert(oldPulses == pulses[X_STEP_PIN] + pulses[Y_STEP_PIN]);
  assert(positionKnown && motionEnabled && run("M114\r").find("POS X0.500") == 0);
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

int main(int argc, char** argv) {
  setup();
  Serial.take();
  if (argc > 1 && std::string(argv[1]) == "geometry") {
    checkSegments();
    return 0;
  }
  if (argc > 1) {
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
}
