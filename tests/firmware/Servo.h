#pragma once
struct Servo {
  int angle = -1;
  int pin = -1;
  bool attached() const { return pin >= 0; }
  void attach(int id) { pin = id; }
  void write(int a) { angle = a; }
  void detach() { pin = -1; }
};
