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
};

class Command {
  public:
    bool handleGcode();
    bool processMessage(const char* line);
    Cmd getCmd() const;
  private: 
    char message[96];
    byte length = 0;
    bool discardLine = false;
    Cmd command = {'\0', 0, NAN, NAN, NAN, 0, NAN, 0, false, NAN};
};

void printErr();
void printFault();
void printComment(char* c);
void printComment(String& s);
void printOk();

#endif





