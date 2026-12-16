"""One G-code command at a time, followed by an M400 completion barrier."""

from binascii import crc_hqx
from dataclasses import dataclass
from math import isfinite
import re
from secrets import randbelow
from threading import Event, Lock
from time import monotonic


class ProtocolError(OSError):
    pass


@dataclass(frozen=True)
class PositionReport:
    x: float
    y: float
    z: float
    branch: int
    shoulder_deg: float
    elbow_deg: float


_NUMBER = r"-?\d+(?:\.\d+)?"
_POSITION = re.compile(
    rf"POS X({_NUMBER}) Y({_NUMBER}) Z({_NUMBER}) B(-?1) SHOULDER ({_NUMBER}) ELBOW ({_NUMBER})"
)


def _position_report(line):
    if line == "POS UNKNOWN":
        return None
    match = _POSITION.fullmatch(line)
    if not match:
        raise ProtocolError(f"Invalid position report: {line}")
    x, y, z, branch, shoulder, elbow = map(float, match.groups())
    if not all(map(isfinite, (x, y, z, shoulder, elbow))) or abs(elbow) > 180:
        raise ProtocolError(f"Invalid position report: {line}")
    return PositionReport(x, y, z, int(branch), shoulder, elbow)


def _checked_line(command, sequence):
    prefix = f"@{sequence:04X}:{command}"
    return f"{prefix}*{crc_hqx(prefix.encode('ascii'), 0xffff):04X}"


class SerialTransport:
    def __init__(self, connection, *, timeout=60.0, trace=None, cancel=None):
        self.connection = connection
        self.timeout = timeout
        self.faulted = False
        self.closed = False
        self.probed = False
        self.trace = trace
        self._cancel = cancel if cancel is not None else Event()
        self.servo_limits: tuple[int, int] | None = None
        self.supports_scara_branch = False
        self.supports_joint_limits = False
        self.supports_geometry_config = False
        self.supports_checked_commands = False
        self._sequence = randbelow(65535)
        self.link_lengths: tuple[float, float] | None = None
        self._lock = Lock()
        self._write_lock = Lock()
        self._buffer = bytearray()

    @classmethod
    def open(cls, config, *, write_timeout=None, trace=None, cancel=None):
        import serial

        connection = serial.Serial(
            config.port, config.baudrate, timeout=0.1,
            write_timeout=config.timeout if write_timeout is None else write_timeout,
        )
        transport = cls(connection, timeout=config.timeout, trace=trace, cancel=cancel)
        try:
            if transport._cancel.wait(config.boot_delay):
                raise ProtocolError("Connection cancelled")
            connection.reset_input_buffer()
            transport.probe()
        except BaseException:
            connection.close()
            raise
        return transport

    def probe(self):
        self._exchange("M115\r", "DONE M115 SCARA-USB/1")

    def _set_capabilities(self, caps):
        """Publish the new controller settings only after a complete M115 response."""
        for flag in ("SCARA_CRC16", "SCARA_BRANCH", "SCARA_LIMITS", "SCARA_GEOMETRY_CONFIG"):
            if caps.get(flag):
                raise ProtocolError(f"Unexpected arguments for {flag}")
        servo_limits = link_lengths = None
        if "SG90" in caps:
            try:
                close, open_ = map(int, caps["SG90"])
                if close == open_ or not (0 <= close <= 180 and 0 <= open_ <= 180):
                    raise ValueError
                servo_limits = (close, open_)
            except ValueError as error:
                raise ProtocolError(f"Invalid servo limits: {caps['SG90']}") from error
        if "SCARA_GEOMETRY" in caps:
            try:
                first, second = map(float, caps["SCARA_GEOMETRY"])
                if not all(0.001 <= length <= 9999 for length in (first, second)):
                    raise ValueError
                link_lengths = (first, second)
            except ValueError as error:
                raise ProtocolError(f"Invalid SCARA dimensions: {caps['SCARA_GEOMETRY']}") from error
        if self.supports_checked_commands and "SCARA_CRC16" not in caps:
            raise ProtocolError("Firmware lost CRC support during session")
        if "SCARA_CRC16" in caps and ("SCARA_BRANCH" not in caps or not servo_limits or not link_lengths):
            raise ProtocolError("Incomplete checked firmware capabilities")
        self.servo_limits = servo_limits
        self.link_lengths = link_lengths
        self.supports_checked_commands = "SCARA_CRC16" in caps
        self.supports_scara_branch = "SCARA_BRANCH" in caps
        self.supports_joint_limits = "SCARA_LIMITS" in caps
        self.supports_geometry_config = "SCARA_GEOMETRY_CONFIG" in caps
        self.probed = True

    def command(self, payload):
        if (not isinstance(payload, str) or not payload or len(payload) > 95 or
                not payload.isascii() or not payload.isprintable() or ";" in payload):
            raise ValueError("Expected one G-code command")
        words = payload.split()
        if not words or words[0].startswith("@") or (
            words[0].startswith("M") and words[0][1:].lstrip("0") in ("115", "400")
        ):
            raise ValueError("Reserved transport command")
        return self._exchange(payload.strip() + "\rM400\r", "DONE M400")

    def barrier(self):
        self._exchange("M400\r", "DONE M400")

    def _line(self, chunk):
        if chunk != b"\n":
            self._buffer.extend(chunk)
            if len(self._buffer) > 256:
                raise ProtocolError("Oversized firmware reply")
            return None
        try:
            line = self._buffer.decode("ascii").strip()
        except UnicodeDecodeError as error:
            raise ProtocolError("Damaged Arduino reply") from error
        self._buffer.clear()
        if self.trace is not None:
            self.trace("RX", line)
        if line == "started":
            raise ProtocolError("Arduino restarted; reference is unknown")
        if line.startswith(("ERR", "rs", "!!")):
            raise ProtocolError(line)
        return line

    def _read_idle(self, *, before_write=False):
        # A buffered DONE must never acknowledge a command we haven't sent.
        # Use a bounded drain even for a continuously talking serial device.
        waiting = getattr(self.connection, "in_waiting", 0)
        if waiting:
            data = self.connection.read(min(waiting, 4096 if before_write else 256))
            for byte in data:
                line = self._line(bytes((byte,)))
                if line and (line == "OFF" or line.startswith(("DONE", "POS ", "CAP "))):
                    raise ProtocolError(f"Unexpected idle reply: {line}")
        if before_write and (self._buffer or getattr(self.connection, "in_waiting", 0)):
            raise ProtocolError("Unfinished reply before command")

    def poll_idle(self):
        """Log unsolicited lines without competing with command replies."""
        if not self._lock.acquire(blocking=False):
            return
        try:
            if not self.closed and not self.faulted:
                self._read_idle()
        except OSError:
            self.stop()
            raise
        finally:
            self._lock.release()

    def _exchange(self, payload, expected):
        with self._lock:
            if self.closed or self.faulted:
                raise ProtocolError("Connection requires recovery")
            command = payload.partition("\r")[0]
            probing = command == "M115"
            capabilities = {}
            if probing:
                self.probed = False
            if self.supports_checked_commands and not probing and command != "M400":
                self._sequence = self._sequence % 65535 + 1
                payload = _checked_line(command, self._sequence) + "\rM400\r"
                expected += f" N{self._sequence}"
            wire = payload.encode("ascii")
            position, got_position, got_off = None, False, False
            try:
                self._read_idle(before_write=True)
                with self._write_lock:
                    if self.closed or self.faulted or self._cancel.is_set():
                        raise ProtocolError("Connection stopped")
                    if self.trace is not None:
                        for sent in payload.splitlines():
                            self.trace("TX", sent)
                    if self.connection.write(wire) != len(wire):
                        raise ProtocolError("Incomplete write; command result is unknown")
                deadline = monotonic() + self.timeout
                while monotonic() < deadline:
                    if self.faulted or self._cancel.is_set():
                        raise ProtocolError("Connection stopped")
                    chunk = self.connection.read(1)
                    if not chunk:
                        continue
                    line = self._line(chunk)
                    if line is None:
                        continue
                    if line == "OFF":
                        if command not in ("OFF", "M18") or got_off:
                            raise ProtocolError("Unexpected OFF; reference is unknown")
                        got_off = True
                    if line.startswith("POS "):
                        if command != "M114" or got_position:
                            raise ProtocolError(f"Unexpected position reply: {line}")
                        position, got_position = _position_report(line), True
                    if line.startswith("CAP "):
                        _, name, *values = line.split()
                        if not probing or name in capabilities:
                            raise ProtocolError(f"Unexpected or duplicate capability: {line}")
                        capabilities[name] = values
                    if line == expected and not self.faulted and not self._cancel.is_set():
                        if probing:
                            self._set_capabilities(capabilities)
                        if command == "M114" and not got_position:
                            raise ProtocolError("Missing position report")
                        if command in ("M18", "OFF") and self.supports_checked_commands and not got_off:
                            raise ProtocolError("Missing OFF acknowledgement")
                        return position
                    if line.startswith("DONE"):
                        raise ProtocolError(f"Unexpected completion: {line}")
                    # Other firmware messages are diagnostic only, never completion.
                raise TimeoutError("Arduino did not confirm completion; command result is unknown")
            except BaseException:
                self.stop()
                raise

    def stop(self):
        """Best-effort release of axes; reconnection needs physical recovery."""
        already_stopped = self.faulted
        self.faulted = True
        if not self.closed and not already_stopped:
            with self._write_lock:
                try:
                    # The firmware discards a line containing NUL. Do not terminate
                    # a partial G1 as valid G-code: it could execute omitted axes.
                    remaining = b"\x00\rM18\r"
                    if self.trace is not None:
                        self.trace("TX", "M18")
                    while remaining:
                        written = self.connection.write(remaining)
                        if not isinstance(written, int) or not 0 < written <= len(remaining):
                            break
                        remaining = remaining[written:]
                except OSError:
                    pass

    def close(self):
        if not self.closed:
            self.stop()
            self.closed = True
            self.connection.close()
