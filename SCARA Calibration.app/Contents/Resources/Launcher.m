#import <Foundation/Foundation.h>
#include <sysexits.h>
#include <unistd.h>

int main(void) {
    @autoreleasepool {
        NSURL *script = [NSBundle.mainBundle URLForResource:@"launch" withExtension:nil];
        if (script == nil) {
            return EX_CONFIG;
        }
        execl("/bin/sh", "sh", script.fileSystemRepresentation, (char *)NULL);
        return EX_OSERR;
    }
}
