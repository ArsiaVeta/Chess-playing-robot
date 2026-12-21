"""Serial peer for exercising the SCARA protocol without connected equipment."""

from dataclasses import replace
import math

from src.robot.scara_config import FIRMWARE_Z_MAX, FIRMWARE_Z_MIN, Point
from src.robot.scara_geometry import check_joint_path, joint_angles


class EmulatedSerial:
    def __init__(self, config):
        self.config = config
        self.position = config.reference
        self.enabled = False
        self.reference_known = False
        self.branch = -1
        self.shoulder = 0.0
        self.shoulder_limits = None
        self.elbow_limits = None
        self.servo_angle: int | None = None
        self.closed = False
        self.endstop_levels = (1, 1, 1)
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
            return (f"CAP SCARA_ENDSTOPS\nCAP SCARA_BRANCH\nCAP SCARA_LIMITS\nCAP SCARA_GEOMETRY_CONFIG\n"
                    f"CAP SCARA_GEOMETRY {self.config.link1:.3f} {self.config.link2:.3f}\n"
                    "CAP SG90 65 95\nDONE M115 SCARA-USB/1")
        if command == "M119":
            x, y, z = self.endstop_levels
            return f"ENDSTOP X{x} Y{y} Z{z}"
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
            self.branch = -1
            self.shoulder = 0.0
            self.reference_known = True
            return "Reference set. Send M17 to enable axes."
        if command == "M17":
            if not self.reference_known:
                raise ValueError("Reference unknown")
            self.enabled = True
            return None
        if command == "M114":
            if not self.reference_known:
                return "POS UNKNOWN"
            x, y, z = (self.position.x, self.position.y, self.position.z)
            _, elbow = joint_angles(x, y, self.config.link1, self.config.link2, self.branch)
            return (f"POS X{x:.3f} Y{y:.3f} Z{z:.3f} B{self.branch} "
                    f"SHOULDER {math.degrees(self.shoulder):.2f} ELBOW {math.degrees(elbow):.2f}")
        operation, _, argument = command.partition(" ")
        if operation == "M669":
            if self.enabled:
                return "ERR Set SCARA link lengths with axes disabled"
            values = {word[0]: float(word[1:]) for word in argument.split()}
            if values.keys() != {"X", "Y"} or not all(0.001 <= length <= 9999 for length in values.values()):
                return "ERR Use M669 X<link1> Y<link2> in mm (0.001..9999)"
            self.config = replace(self.config, link1=values["X"], link2=values["Y"], slots={}, reserve={})
            self.reference_known = False
            return None
        if operation == "M665":
            if self.enabled:
                raise ValueError("Disable axes before setting joint limits")
            bounds = {word[0]: float(word[1:]) for word in argument.split()}
            if bounds.keys() - set("XYZE"):
                raise ValueError("Invalid joint limits")
            limits = replace(self.config, shoulder_limits=self._limits(bounds, "X", "Y"),
                             elbow_limits=self._limits(bounds, "Z", "E"))
            self.shoulder_limits = limits.shoulder_limits
            self.elbow_limits = limits.elbow_limits
            return None
        if operation in ("M3", "M5"):
            angle = 65 if operation == "M3" else 95
            if argument:
                if not argument.startswith("T"):
                    raise ValueError("Invalid servo command")
                angle = int(argument[1:])
                if not 65 <= angle <= 95:
                    raise ValueError("Servo angle outside calibrated limits")
            self.servo_angle = angle
            return None
        if operation in ("G4", "M106", "M107"):
            return None
        if operation in ("G0", "G1"):
            if not self.enabled or not self.reference_known:
                raise ValueError("Motors not initialized")
            values = {word[0]: float(word[1:]) for word in command.split()[1:]}
            branch = values.pop("B", self.branch)
            if branch not in (-1, 1) or values.keys() - set("XYZF") or values.get("F", 0) < 0:
                raise ValueError("Invalid move")
            point = Point(values.get("X", self.position.x), values.get("Y", self.position.y),
                          values.get("Z", self.position.z))
            if not FIRMWARE_Z_MIN <= point.z <= FIRMWARE_Z_MAX:
                raise ValueError("Move outside firmware Z limits")
            self.config.check_segment(replace(self.position, z=0), replace(point, z=0))
            if branch != self.branch:
                ref = self.config.reference
                if self.position.x != ref.x or self.position.y != ref.y or abs(self.shoulder) >= 1e-5:
                    return "ERR SCARA branch change requires straight reference XY"
            try:
                _, shoulder = check_joint_path((self.position, point), self.config.link1, self.config.link2, int(branch),
                                               start_shoulder=self.shoulder, shoulder_limits=self.shoulder_limits,
                                               elbow_limits=self.elbow_limits)
            except ValueError:
                return "ERR SCARA path exceeds joint limits"
            self.branch = int(branch)
            self.shoulder = shoulder
            self.position = point
            return None
        raise ValueError("Unsupported command")

    @staticmethod
    def _limits(bounds, first, second):
        return (bounds[first], bounds[second]) if first in bounds or second in bounds else None

    def read(self, size=1):
        result = bytes(self._response[:size])
        del self._response[:size]
        return result

    @property
    def in_waiting(self):
        return len(self._response)

    def close(self):
        self.closed = True
