"""One G-code command at a time, followed by an M400 completion barrier."""

from math import isfinite
from threading import Event, Lock
from time import monotonic


class ProtocolError(OSError):
    pass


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
        self.probed = False
        self.servo_limits = None
        self.supports_scara_branch = False
        self.supports_joint_limits = False
        self.supports_geometry_config = False
        self.link_lengths = None
        self._exchange("M115\r", "DONE M115 SCARA-USB/1")
        self.probed = True

    def command(self, payload):
        if (not isinstance(payload, str) or not payload or len(payload) > 95 or
                not payload.isascii() or not payload.isprintable() or ";" in payload):
            raise ValueError("Expected one G-code command")
        words = payload.split()
        if not words or (words[0].startswith("M") and words[0][1:].lstrip("0") in ("115", "400")):
            raise ValueError("Reserved transport command")
        self._exchange(payload.strip() + "\rM400\r", "DONE M400")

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
            wire = payload.encode("ascii")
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
                    if line == "OFF" and payload.split("\r", 1)[0] not in ("OFF", "M18"):
                        raise ProtocolError("Unexpected OFF; reference is unknown")
                    if line.startswith("POS ") and not payload.startswith("M114\r"):
                        raise ProtocolError(f"Unexpected position reply: {line}")
                    if expected.startswith("DONE M115") and line.startswith("CAP SG90 "):
                        try:
                            limits = tuple(map(int, line.split()[2:]))
                        except ValueError as error:
                            raise ProtocolError(f"Invalid servo limits: {line}") from error
                        if len(set(limits)) != 2 or len(limits) != 2 or not all(0 <= angle <= 180 for angle in limits):
                            raise ProtocolError(f"Invalid servo limits: {line}")
                        self.servo_limits = limits
                    if expected.startswith("DONE M115") and line == "CAP SCARA_BRANCH":
                        self.supports_scara_branch = True
                    if expected.startswith("DONE M115") and line == "CAP SCARA_LIMITS":
                        self.supports_joint_limits = True
                    if expected.startswith("DONE M115") and line == "CAP SCARA_GEOMETRY_CONFIG":
                        self.supports_geometry_config = True
                    if expected.startswith("DONE M115") and line.startswith("CAP SCARA_GEOMETRY "):
                        try:
                            first, second = map(float, line.split()[2:])
                        except ValueError as error:
                            raise ProtocolError(f"Invalid SCARA dimensions: {line}") from error
                        if not all(isfinite(length) and length > 0 for length in (first, second)):
                            raise ProtocolError(f"Invalid SCARA dimensions: {line}")
                        self.link_lengths = (first, second)
                    if line == expected and not self.faulted and not self._cancel.is_set():
                        return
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
