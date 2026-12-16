"""Exercise the actual Arduino dispatcher on a host with a deterministic clock."""

from pathlib import Path
import shutil
import subprocess

import chess
import pytest

from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import Point, ScaraConfig
from src.robot.serial_transport import SerialTransport


@pytest.fixture(scope="module")
def firmware(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("A C++17 compiler is required for the host firmware tests")
    host = Path(__file__).parent / "firmware"
    sketch = host.parents[1] / "arduino-firmware" / "robotArm"
    executable = tmp_path_factory.mktemp("avr") / "firmware_test"
    sources = ["RampsStepper", "endstop", "command", "robotGeometry", "fanControl", "interpolation"]
    subprocess.run([
        compiler, "-std=c++17", "-Wall", "-Wextra", "-I", host, "-I", sketch,
        host / "firmware_test.cpp", *(sketch / f"{name}.cpp" for name in sources), "-o", executable,
    ], check=True, timeout=90)
    return executable


def test_sketch_with_mock_clock_and_pins(firmware):
    subprocess.run([firmware], check=True, timeout=10)


class SketchSerial:
    def __init__(self, process):
        self.process = process
        self.buffer = bytearray()

    def write(self, data):
        self.process.stdin.write(data + b"\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise OSError("sketch exited")
            if line == b"#\n":
                break
            self.buffer.extend(line)
        return len(data)

    def read(self, size):
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result

    @property
    def in_waiting(self):
        return len(self.buffer)

    def close(self):
        self.process.stdin.close()


def test_python_driver_with_compiled_sketch(firmware):
    config = ScaraConfig(link1=151.125, link2=164.384, shoulder_limits=(-170, 170),
                         elbow_limits=(-170, 170))
    with subprocess.Popen([firmware, "bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        replies = []
        arm = ScaraArm(chess.Board(), config, SerialTransport(peer, trace=lambda *args: replies.append(args)))
        try:
            arm.initialize(reference_confirmed=True)
            assert arm.transport.servo_limits == (85, 65)
            assert arm.transport.link_lengths == (151.125, 164.384)
            for branch in (1, -1):
                arm.jog(Point(160, 80, -7), branch=branch)
                arm.transport.command("M114")
                assert any(text.startswith(f"POS X160.000 Y80.000 Z-7.000 B{branch} ") for _, text in replies)
                arm.move_to(config.reference)
            assert not arm.transport.faulted
        finally:
            arm.close()
