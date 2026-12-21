#ifndef COMMAND_H_
#define COMMAND_H_

#include <Arduino.h>

struct Cmd {
  char id;
  int num;
  float valueX;
  float valueY;
  float valueZ;
  float valueF;
  float valueE;
  float valueT;
  bool hasT;
  float valueB;
  uint16_t sequence; // 0 for an unnumbered legacy command
};

class Command {
  public:
    bool handleGcode();
    bool processMessage(const char* line);
    Cmd getCmd() const;
  private:
    char message[96 + 11]; // @NNNN:<up to 95 ASCII bytes>*CCCC
    byte length = 0;
    bool discardLine = false;
    Cmd command = {'\0', 0, NAN, NAN, NAN, 0, NAN, 0, false, NAN, 0};
};

void printErr();
void printFault();
void printComment(char* c);
void printComment(String& s);
void printOk();

#endif





