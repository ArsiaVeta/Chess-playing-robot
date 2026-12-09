"""One G-code command at a time, followed by an M400 completion barrier."""

from threading import Lock
from time import monotonic, sleep


class ProtocolError(OSError):
    pass


class SerialTransport:
    def __init__(self, connection, *, timeout=60.0):
        self.connection = connection
        self.timeout = timeout
        self.faulted = False
        self.closed = False
        self._lock = Lock()

    @classmethod
    def open(cls, config):
        import serial

        connection = serial.Serial(
            config.port, config.baudrate, timeout=0.1, write_timeout=config.timeout
        )
        transport = cls(connection, timeout=config.timeout)
        try:
            sleep(config.boot_delay)
            connection.reset_input_buffer()
            transport.probe()
        except BaseException:
            connection.close()
            raise
        return transport

    def probe(self):
        self._exchange("M115\r", "DONE M115 SCARA-USB/1")

    def command(self, payload):
        if not payload or any(c in payload for c in "\r\n;"):
            raise ValueError("Expected one G-code command")
        if payload.split()[0] in ("M115", "M400"):
            raise ValueError("Reserved transport command")
        self._exchange(payload + "\rM400\r", "DONE M400")

    def _exchange(self, payload, expected):
        with self._lock:
            if self.closed or self.faulted:
                raise ProtocolError("Connection requires recovery")
            wire = payload.encode("ascii")
            try:
                if self.connection.write(wire) != len(wire):
                    raise ProtocolError("Incomplete write; command result is unknown")
                deadline = monotonic() + self.timeout
                buffer = bytearray()
                while monotonic() < deadline:
                    if self.faulted:
                        raise ProtocolError("Connection stopped")
                    chunk = self.connection.read(1)
                    if not chunk:
                        continue
                    if chunk != b"\n":
                        buffer.extend(chunk)
                        if len(buffer) > 256:
                            raise ProtocolError("Oversized firmware reply")
                        continue
                    line = buffer.decode("ascii").strip()
                    buffer.clear()
                    if line == expected:
                        return
                    if line == "started":
                        raise ProtocolError("Arduino restarted; reference is unknown")
                    if line.startswith(("ERR", "rs", "!!")):
                        raise ProtocolError(line)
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
            try:
                # The firmware discards a line containing NUL. Do not terminate
                # a partial G1 as valid G-code: it could execute omitted axes.
                remaining = b"\x00\rM18\r"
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
