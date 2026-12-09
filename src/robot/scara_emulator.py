"""Serial peer for exercising the SCARA protocol without connected equipment."""

from src.robot.scara_config import Point


class EmulatedSerial:
    def __init__(self, config):
        self.config = config
        self.position = config.reference
        self.enabled = False
        self.reference_known = False
        self.closed = False
        self.commands = []
        self._response = bytearray()
        self._input = bytearray()

    def write(self, data):
        if self.closed:
            raise OSError("Connection closed")
        self._input.extend(data)
        while b"\r" in self._input:
            line, _, rest = self._input.partition(b"\r")
            self._input = bytearray(rest)
            command = line.decode("ascii")
            self.commands.append(command)
            try:
                response = self._execute(command)
            except (ValueError, KeyError):
                response = "ERR Invalid command or state"
            if response:
                self._response.extend((response + "\n").encode("ascii"))
        return len(data)

    def _execute(self, command):
        # Match Command::handleGcode(): NUL invalidates the entire input line.
        if "\x00" in command:
            return "rs"
        if command == "M115":
            return "DONE M115 SCARA-USB/1"
        if command == "M400":
            return "DONE M400"
        if command == "M18":
            self.enabled = False
            self.reference_known = False
            return "OFF"
        if command == "G92":
            if self.enabled:
                raise ValueError("Disable before setting reference")
            self.position = self.config.reference
            self.reference_known = True
            return "Reference set. Send M17 to enable axes."
        if command == "M17":
            if not self.reference_known:
                raise ValueError("Reference unknown")
            self.enabled = True
            return None
        if command in ("M3", "M5"):
            return None
        if command.startswith("G1 "):
            if not self.enabled or not self.reference_known:
                raise ValueError("Motors not initialized")
            values = {word[0]: float(word[1:]) for word in command.split()[1:]}
            if set(values) != {"X", "Y", "Z", "F"} or values["F"] < 5:
                raise ValueError("Invalid move")
            point = Point(values["X"], values["Y"], values["Z"])
            self.config.check_segment(self.position, point)
            self.position = point
            return None
        raise ValueError("Unsupported command")

    def read(self, size=1):
        result = bytes(self._response[:size])
        del self._response[:size]
        return result

    def close(self):
        self.closed = True
