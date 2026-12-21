#pragma once

// 200 steps * 16 microsteps * 72/16 = 40 pulses/degree.
// X/Y compensation = (62/16)*(62/33)*(33/62)/(72/16) = 31/36.
struct ShoulderScan {
  enum Phase { IDLE, Z_SEEK, Z_BACK, Z_FINE, LEAVE_PLUS, CLEAR_PLUS, ENTER_PLUS, LEAVE_MINUS,
               CLEAR_MINUS, ENTER_MINUS, RETURN_ZERO };
  Phase phase = IDLE;
  bool center = false, pair = false, elbow = false, withZ = false;
  bool teaching = false, repeat = false;
  int shoulderMinus = 0, shoulderPlus = 0;
  bool retryPending = false, secondPass = false;
  int firstTarget = 0;
  int firstZ = 0;
  // 3200 * (62/16) * (62/33) / 360 = 64.71 pulses/degree.
  static bool validElbow(int minus, int plus) {
    return minus >= 8 && plus >= 8 && minus <= 1023 && plus <= 1023 &&
           minus + plus >= 1036 && minus + plus <= 1876;
  }
  void startRotation(bool isElbow) {
    elbow = isElbow;
    phase = LEAVE_PLUS;
    pos = turn = plus = minus = target = consecutive = 0;
    started = millis();
    last = micros();
  }
  byte consecutive = 0;
  int pos = 0, turn = 0, plus = 0, minus = 0, target = 0;
  int savedPlus = 0, savedMinus = 0;
  unsigned long started = 0, last = 0;
  bool active() const { return phase != IDLE; }
  static bool valid(int left, int right) {
    return left >= 8 && right >= 8 && left <= 548 && right <= 548 &&
           left + right >= 480 && left + right <= 960;
  }
};
