#include "config.h"
#include "command.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char* skipSpaces(const char* line) {
  while (*line == ' ' || *line == '\t') {
    ++line;
  }
  return line;
}

static bool endsWord(char c) {
  return c == '\0' || c == ';' || c == ' ' || c == '\t';
}

static bool readHex16(const char* p, uint16_t& result) {
  result = 0;
  for (byte i = 0; i < 4; ++i) {
    char c = p[i];
    byte digit;
    if ('0' <= c && c <= '9') digit = c - '0';
    else if ('A' <= c && c <= 'F') digit = c - 'A' + 10;
    else return false;
    result = (uint16_t)((result << 4) | digit);
  }
  return true;
}

// CRC-16/CCITT over the exact bytes "@NNNN:command", initial value 0xffff.
// Verify before parsing any axis. Numbers and CRC are four uppercase hex digits.
static bool unpackCommand(char* message, byte length, uint16_t& sequence) {
  if (length < 12 || message[5] != ':' || message[length - 5] != '*') return false;
  uint16_t expected;
  if (!readHex16(message + 1, sequence) || !sequence ||
      !readHex16(message + length - 4, expected)) return false;
  uint16_t crc = 0xffff;
  for (byte i = 0; i < length - 5; ++i) {
    crc ^= (uint16_t)(byte)message[i] << 8;
    for (byte bit = 0; bit < 8; ++bit)
      crc = (uint16_t)((crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0));
  }
  if (crc != expected) return false;
  message[length - 5] = '\0';
  return true;
}

static const char* allowedWords(char id, int number) {
  if (id == 'G') {
    switch (number) {
      case 0:
      case 1: return RAIL ? "XYZEBF" : "XYZBF";
      case 4: return "T";
      case 28:
      case 92: return "";
    }
  } else if (id == 'M') {
    switch (number) {
      case 3:
      case 5: return "T";
      case 676: return "TXYZ";
      case 675: return "TXYZE";
      case 665: return "XYZE";
      case 669:
      case 670: return "XY";
      case 17:
      case 18:
      case 106:
      case 107:
      case 114:
      case 115:
      case 674: return "Z";
      case 673:
      case 672:
      case 671:
      case 119:
      case 400: return "";
    }
  }
  return nullptr;
}

bool Command::handleGcode() {
  while (SERIALX.available()) {
    char c = SERIALX.read();
    if (c == '\r' || c == '\n') {
      const byte bytes = length;
      message[bytes] = '\0';
      length = 0;
      uint16_t sequence = 0;
      const bool checked = message[0] == '@';
      const bool valid = !discardLine && (checked ? unpackCommand(message, bytes, sequence) : bytes <= 95);
      const char* line = valid ? skipSpaces(message + (checked ? 6 : 0)) : message;
      if (!valid) {
        discardLine = false;
        printErr();
      } else if (!checked && (*line == '\0' || *line == ';')) {
        continue;
      } else if (processMessage(line)) {
        command.sequence = sequence;
        return true;
      } else if (checked && (*line == '\0' || *line == ';')) {
        printErr();
      }
      // Do not swallow a bad line and dispatch the next motion as if it
      // belonged to a valid batch. The dispatcher will cancel the queue.
      command.id = '?';
      return true;
    } else if (c == '\0' || length == sizeof(message) - 1) {
      discardLine = true;
    } else if (!discardLine) {
      message[length++] = c;
    }
  }
  return false;
}

bool Command::processMessage(const char* line) {
  line = skipSpaces(line);
  if (*line == '\0' || *line == ';') {
    return false;
  }

  Cmd parsed = {*line++, 0, NAN, NAN, NAN, 0, NAN, 0, false, NAN, 0};
  if (parsed.id == 'O' && strncmp(line, "FF", 2) == 0) {
    line = skipSpaces(line + 2);
    if (*line == '\0' || *line == ';') {
      parsed.id = 'M';
      parsed.num = 18;
      command = parsed;
      return true;
    }
  }

  char* end;
  if (parsed.id == 'X' || parsed.id == 'Y' || parsed.id == 'Z') {
    const char* steps = skipSpaces(line);
    long count = strtol(steps, &end, 10);
    const char* tail = skipSpaces(end);
    if (steps == line || end == steps || count == 0 || count < -JOG_MAX_STEPS ||
        count > JOG_MAX_STEPS || (*tail != '\0' && *tail != ';')) {
      SERIALX.println(F("ERR Use X/Y/Z +/-1..200"));
      return false;
    }
    parsed.num = count;
    command = parsed;
    return true;
  }

  if ((parsed.id != 'G' && parsed.id != 'M') || *line < '0' || *line > '9') {
    printErr();
    return false;
  }
  long number = strtol(line, &end, 10);
  if (number > 32767 || !endsWord(*end)) {
    printErr();
    return false;
  }
  parsed.num = number;
  const char* allowed = allowedWords(parsed.id, parsed.num);
  if (!allowed) {
    printErr();
    return false;
  }

  unsigned int seen = 0;
  for (line = skipSpaces(end); *line != '\0' && *line != ';'; line = skipSpaces(end)) {
    char word = *line++;
    const char* found = strchr(allowed, word);
    if (!found || endsWord(*line) || (seen & (1U << (found - allowed)))) {
      printErr();
      return false;
    }
    seen |= 1U << (found - allowed);
    float value = strtod(line, &end);
    if (end == line || !endsWord(*end) || !isfinite(value)) {
      printErr();
      return false;
    }
    switch (word) {
      case 'X': parsed.valueX = value; break;
      case 'Y': parsed.valueY = value; break;
      case 'Z': parsed.valueZ = value; break;
      case 'E': parsed.valueE = value; break;
      case 'F': parsed.valueF = value; break;
      case 'T': parsed.valueT = value; parsed.hasT = true; break;
      case 'B': parsed.valueB = value; break;
      default: printErr(); return false;
    }
  }

  if ((parsed.id == 'G' && parsed.num == 4 && !parsed.hasT) ||
      (parsed.id == 'G' && parsed.num <= 1 && isnan(parsed.valueX) && isnan(parsed.valueY) &&
       isnan(parsed.valueZ) && isnan(parsed.valueE)) ||
      (parsed.id == 'M' && parsed.num == 669 && (isnan(parsed.valueX) || isnan(parsed.valueY)))) {
    printErr();
    return false;
  }
  command = parsed;
  return true;
}

Cmd Command::getCmd() const {
  return command;
}

void printErr() {
  SERIALX.println("rs"); // resend
}

void printFault() {
  SERIALX.println("!!");
}

void printComment(char* c) {
  SERIALX.print("// ");
  SERIALX.println(c);
}

void printComment(String& s) {
  SERIALX.print("// ");
  SERIALX.println(s);
}

void printOk() {
  //SERIALX.println("ok");
}
