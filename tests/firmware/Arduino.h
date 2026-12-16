#pragma once
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

// Small host-only double. No serial port or GPIO is opened by the tests.
using byte = unsigned char;
using String = std::string;
using __FlashStringHelper = char;
using std::min;
using std::max;
#define F(s) s
#define PI 3.14159265358979323846f
#define HALF_PI (PI / 2)
#define TWO_PI (PI * 2)
#define RAD_TO_DEG (180.0f / PI)
#define DEG_TO_RAD (PI / 180.0f)
constexpr int HIGH = 1, LOW = 0, OUTPUT = 1, INPUT_PULLUP = 2;

inline unsigned long clockUs;
inline int pins[128], pulses[128];
inline void pinMode(int, int) {}
inline void digitalWrite(int pin, int value) {
  if (value && !pins[pin]) ++pulses[pin];
  pins[pin] = value;
}
inline int digitalRead(int pin) { return pins[pin]; }
inline unsigned long micros() { return clockUs; }
inline unsigned long millis() { return clockUs / 1000UL; }
inline void delayMicroseconds(unsigned long us) { clockUs += us; }
template<class T> T constrain(T x, T a, T b) { return std::clamp(x, a, b); }

struct SerialDouble {
  std::string in;
  std::ostringstream out;
  void begin(int) {}
  bool available() { return !in.empty(); }
  char read() {
    char value = in.front();
    in.erase(0, 1);
    return value;
  }
  template<class T> void print(T value) { out << value; }
  void print(float value, int precision) {
    out << std::fixed << std::setprecision(precision) << value;
  }
  template<class... Args> void println(Args... args) {
    if constexpr (sizeof...(args)) print(args...);
    out << '\n';
  }
  std::string take() {
    auto result = out.str();
    out.str("");
    return result;
  }
};
inline SerialDouble Serial;
