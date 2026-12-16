"""Exercise the actual Arduino dispatcher on a host with a deterministic clock."""

from pathlib import Path
from random import Random
import shutil
import subprocess

import chess
import pytest

from src.robot.scara_arm import ScaraArm
from src.robot.move_planner import plan_move
from src.robot.scara_config import BoardCalibration, Point, ScaraConfig
from src.robot.serial_transport import SerialTransport, _checked_line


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


def test_firmware_and_python_agree_on_extrema_and_unwrapped_shoulder(firmware):
    rng = Random(4835)
    queries, expected = [], []
    for first, second in [(153, 161), (161, 153), (160, 160), (151.125, 164.384)]:
        config = ScaraConfig(link1=first, link2=second, shoulder_limits=(-360, 360))
        for _ in range(500):
            coords = [round(rng.uniform(-215, 215), 3) for _ in range(4)]
            start, end = Point(*coords[:2], 0), Point(*coords[2:], 0)
            for branch in (-1, 1):
                queries.append(" ".join(map(str, (first, second, branch, *coords))))
                try:
                    expected.append(config.check_joint_path(start, end, branch))
                except ValueError:
                    expected.append(None)
    result = subprocess.run([firmware, "geometry"], text=True, input="\n".join(queries),
                            check=True, capture_output=True, timeout=10)
    for query, answer, angles in zip(queries, result.stdout.splitlines(), expected, strict=True):
        if angles is None:
            assert answer == "blocked", query
        else:
            assert answer != "blocked", query
            assert tuple(map(float, answer.split())) == pytest.approx(angles, abs=0.0001), query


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


@pytest.fixture
def sketch(firmware):
    with subprocess.Popen([firmware, "bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            yield peer
        finally:
            peer.close()


def exchange(peer, wire):
    peer.write(wire.encode("ascii") + b"\r")
    return peer.read(peer.in_waiting).decode("ascii").splitlines()


def test_corrupt_envelope_cancels_the_batch_before_any_axis_can_move(sketch):
    move = "G1 X200 Y60 Z-5 F50 B1"
    frame = _checked_line(move, 47881)
    invalid = [frame[:i] + chr(ord(c) ^ 1) + frame[i + 1:] for i, c in enumerate(frame)]
    invalid += [frame[:-1], frame[1:], frame + "a", _checked_line(move, 0), _checked_line(" ", 1),
                _checked_line(move + " " * 96, 123)]
    for line in invalid:
        exchange(sketch, "M18\rG92\rM17")
        before = exchange(sketch, "M114")
        assert before[0].startswith("POS X314.000 Y0.000 Z0.000")
        replies = exchange(sketch, line + "\rG1 X100\rM400")
        assert replies[0] == "rs", (line, replies)
        assert not any(reply.startswith("DONE") for reply in replies)
        assert exchange(sketch, "M114") == before


def test_numbered_session_rejects_replay_and_unchecked_moves_and_allows_plain_stop(sketch):
    def checked(command, sequence):
        return exchange(sketch, _checked_line(command, sequence) + "\rM400")

    for bad in [_checked_line("G1 X200", 1), _checked_line("G1 X200", 3), "G1 X200"]:
        assert checked("M18", 65534) == ["OFF", "DONE M400 N65534"]
        assert checked("G92", 65535)[-1] == "DONE M400 N65535"
        assert checked("M17", 1) == ["DONE M400 N1"]
        assert exchange(sketch, "M400") == ["DONE M400"]
        assert exchange(sketch, bad + "\rM400")[0].startswith("ERR Invalid command sequence")
        assert exchange(sketch, "M18\rM400") == ["OFF", "DONE M400"]
        assert exchange(sketch, "M114") == ["POS UNKNOWN"]


def test_python_driver_with_compiled_sketch(firmware):
    config = ScaraConfig(link1=151.125, link2=164.384, shoulder_limits=(-170, 170),
                         elbow_limits=(-170, 170))
    with subprocess.Popen([firmware, "bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        replies = []
        arm = ScaraArm(chess.Board(), config, SerialTransport(peer, trace=lambda *args: replies.append(args)))
        try:
            arm.initialize(reference_confirmed=True)
            assert arm.transport.supports_checked_commands
            assert any(line.startswith("@") and ":G92*" in line for direction, line in replies if direction == "TX")
            assert arm.transport.servo_limits == (85, 65)
            assert arm.transport.link_lengths == (151.125, 164.384)
            for branch in (1, -1):
                arm.jog(Point(160, 80, -7), branch=branch)
                report = arm.verify_position()
                assert (report.x, report.y, report.z, report.branch) == (160, 80, -7, branch)
                assert any(text.startswith(f"POS X160.000 Y80.000 Z-7.000 B{branch} ") for _, text in replies)
                arm.move_to(config.reference)
            assert not arm.transport.faulted
        finally:
            arm.close()


def test_trial_and_capture_with_checked_firmware_and_negative_z_up(sketch):
    calibration = BoardCalibration(Point(270.5, -115, -3), Point(271, 115, -3), Point(39.5, -118, -3))
    config = ScaraConfig(board_calibration=calibration, z_positive_up=False, travel_z=-50,
                         grip_z=-15, release_z=-17, slots={"outside": (155, 140)})
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    actions = plan_move(board, chess.Move.from_uci("e4d5"), capture_slots=("outside",)).actions
    arm = ScaraArm(board, config, SerialTransport(sketch))
    arm.initialize(reference_confirmed=True)
    planned = arm.plan_trial(board, actions, calibration, speed=50)
    sent = []
    arm.execute_trial(board, actions, calibration, speed=50, on_command=sent.append)
    assert sent == planned and arm.position == config.reference and arm.pieces == board.piece_map()
    assert sum(command.wire == "M3" for command in sent) == 2
    assert sum(command.wire == "M5" for command in sent) == 4
    for action in actions:
        assert arm.execute(action).success
    board.push_uci("e4d5")
    assert arm.pieces == board.piece_map() and arm.captured["outside"].symbol() == "p"
    arm.close()
