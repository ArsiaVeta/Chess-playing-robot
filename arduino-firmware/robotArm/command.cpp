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

bool Command::handleGcode() {
  while (SERIALX.available()) {
    char c = SERIALX.read();
    if (c == '\r' || c == '\n') {
      message[length] = '\0';
      length = 0;
      if (discardLine) {
        discardLine = false;
        printErr();
      } else if (processMessage(message)) {
        return true;
      }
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

  Cmd parsed = {*line++, 0, NAN, NAN, NAN, 0, NAN, 0, false, NAN};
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
  if (number > INT_MAX || !endsWord(*end)) {
    printErr();
    return false;
  }
  parsed.num = number;

  for (line = skipSpaces(end); *line != '\0' && *line != ';'; line = skipSpaces(end)) {
    char word = *line++;
    // A word with a missing number must not become a zero coordinate.
    if (endsWord(*line)) {
      printErr();
      return false;
    }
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
