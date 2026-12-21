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
from src.robot.serial_transport import JointSearchError, SerialTransport, _checked_line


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
        exchange(sketch, "M18\rM674 Z-83\rG92\rM17")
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
        assert checked("M18", 65533) == ["OFF", "DONE M400 N65533"]
        assert checked("M674 Z-83", 65534) == ["DONE M400 N65534"]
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


def test_trial_and_capture_with_checked_firmware_and_top_zero(sketch):
    calibration = BoardCalibration(Point(270.5, -115, -3), Point(271, 115, -3), Point(39.5, -118, -3))
    config = ScaraConfig(board_calibration=calibration, z_positive_up=True, travel_z=0,
                         grip_z=-35, release_z=-33, slots={"outside": (155, 140)})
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


def test_checked_optical_read_without_reference(sketch):
    transport = SerialTransport(sketch, timeout=1)
    transport.probe()
    assert transport.supports_checked_commands and transport.supports_endstops
    assert transport.command("M119") == dict(X=0, Y=0, Z=0)
    assert transport.command("M114") is None


def test_checked_shoulder_teach_and_home(firmware):
    with subprocess.Popen([firmware, "flag"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            edges = None
            for center in (False, False, True):
                transport = SerialTransport(peer, timeout=1)
                arm = ScaraArm(chess.Board(None), ScaraConfig(), transport)
                edges = arm.initialize(reference_confirmed=True, shoulder_scan=True, center=center,
                                       edges=None if center else edges)
                assert edges == (330, 390)
                assert arm.ready and arm.position == arm.config.reference
                assert arm.verify_position().shoulder_deg == 0
                transport.command("M18")
        finally:
            peer.close()

@pytest.mark.parametrize("with_z", [False, True])
def test_optical_pair_and_all(firmware, with_z):
    with subprocess.Popen([firmware, "all"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            transport = SerialTransport(peer, timeout=1)
            arm = ScaraArm(chess.Board(None), ScaraConfig(min_z=-90), transport)
            result = arm.initialize(reference_confirmed=True, shoulder_scan=True, center=True,
                                    pair=True, with_z=with_z)
            assert transport.extended_elbow
            assert result == ((330, 390), (710, 750))
            assert arm.ready and arm.verify_position().z == 0
            assert transport.command("M119") == dict(X=1, Y=1, Z=int(with_z))
            arm.jog(Point(314, 0, -5))
            transport.command("M674 Z-85")
            arm.jog(Point(314, 0, 0))
            with pytest.raises(OSError):
                transport.command("G1 Z-86 F10")
        finally:
            peer.close()


def test_no_old_client_reference_or_positive_z(sketch):
    assert exchange(sketch, "G92")[0].startswith("ERR")
    exchange(sketch, "M18\rM674 Z-80\rG92\rM17")
    assert exchange(sketch, "G1 Z1 F10")[0].startswith("ERR")


def test_teach_reacquire_and_rehome_after_capture(firmware):
    with subprocess.Popen([firmware, "all"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            trace = []
            transport = SerialTransport(peer, timeout=1, trace=lambda d, l: trace.append((d, l)))
            calibration = BoardCalibration(Point(270.5, -115, -3), Point(271, 115, -3), Point(39.5, -118, -3))
            config = ScaraConfig(board_calibration=calibration, travel_z=-3, grip_z=-54, release_z=-52,
                                 link1=152.61, link2=161.38, slots={"outside": (155, 140)},
                                 wait_xyz=(155, 125, -2), rehome_after_move=True)
            board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
            arm = ScaraArm(board, config, transport)
            options = dict(reference_confirmed=True, shoulder_scan=True, center=True, pair=True)
            expected = ((330, 390), (710, 750))
            assert arm.initialize(**options, teach_pair=True) == expected
            assert arm.home_edges == expected
            transport.command("M18")
            arm = ScaraArm(board, config, transport)
            arm.home_edges = expected
            assert arm.initialize(**options, with_z=True) == expected
            trace.clear()
            arm.jog(Point(160, 80, -7))
            assert arm.rehome() == config.reference
            assert arm.ready and arm.verify_position().z == 0
            actions = plan_move(board, chess.Move.from_uci("e4d5"), capture_slots=("outside",)).actions
            planned = arm.plan_trial(board, actions, calibration, speed=50)
            assert sum(c.wire.startswith("M675") for c in planned) == 1
            assert planned[-1].position == config.reference
            assert planned[-2].position == config.reference
            # An older controller must never fall back to a full Z search.
            transport.repeat_joints = False
            before = len(trace)
            with pytest.raises(ValueError, match="обновите прошивку"):
                arm.plan_trial(board, actions, calibration, speed=50)
            assert len(trace) == before
            transport.repeat_joints = True
            assert arm.execute_step(actions[0], final=False).success
            assert arm.execute_step(actions[1], final=True).success
            assert arm.position == config.reference
            sent = [l for d,l in trace if d == "TX"]
            assert not any("M18" in l for l in sent)
            assert sum("M675 T3 X710 Y750 Z330 E390" in l for l in sent) == 1
            assert sum("M675 T4 X710 Y750 Z330 E390" in l for l in sent) == 1
            assert trace.count(("RX", "ZHOME OK")) == 1
            with pytest.raises(OSError, match="Expected straight"):
                transport.command("M675 T3 X0 Y0 Z0 E0")
        finally:
            peer.close()


@pytest.mark.parametrize("options,expected", [
    ({}, None),
    (dict(shoulder_scan=True, center=True), "T5 X0 Y0 Z0 E0"),
    (dict(shoulder_scan=True, edges=(330, 390)), "T5 X0 Y0 Z330 E390"),
    (dict(shoulder_scan=True), "T5 X0 Y0 Z330 E390"),
    (dict(shoulder_scan=True, center=True, pair=True), "T4 X710 Y750 Z330 E390"),
    (dict(shoulder_scan=True, center=True, pair=True, teach_pair=True), "T4 X710 Y750 Z330 E390"),
])
def test_repeat_selected_reference_without_z(firmware, options, expected):
    with subprocess.Popen([firmware, "all"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            trace = []
            transport = SerialTransport(peer, timeout=1, trace=lambda d, l: trace.append((d, l)))
            config = ScaraConfig(link1=152.61, link2=161.38, travel_z=-3, rehome_after_move=True)
            arm = ScaraArm(chess.Board(), config, transport)
            arm.home_edges = ((330, 390), (710, 750))
            arm.initialize(reference_confirmed=True, **options)
            arm.jog(Point(160, 80, -7))
            trace.clear()
            assert arm.rehome() == config.reference
            assert arm.verify_position().z == 0
            scans = [l for d, l in trace if d == "TX" and "M675" in l]
            if expected:
                assert len(scans) == 1 and "M675 " + expected in scans[0]
                assert arm._rehome_command(after_move=True).wire == "M675 " + expected
            else:
                assert scans == [] and arm._rehome_command(after_move=True) is None
            assert not any("ZHOME" in l or "M18" in l for _, l in trace)
            arm.jog(Point(config.reference.x, 0, -1))
            with pytest.raises(OSError, match="Expected straight"):
                transport.command("M675 T4 X0 Y0 Z0 E0")
        finally:
            peer.close()


@pytest.mark.parametrize("teach", [False, True])
def test_microsteps_before_and_after_reference(firmware, teach):
    with subprocess.Popen([firmware, "all"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            trace = []
            transport = SerialTransport(peer, timeout=1, trace=lambda d, l: trace.append((d, l)))
            transport.probe()
            cfg = ScaraConfig(link1=152.61, link2=161.38, travel_z=-3)
            arm = ScaraArm(chess.Board(), cfg, transport)
            assert transport.motor_trim
            assert arm.trim_motor("X", -1)["X"] == 1
            trace.clear()
            arm.trim_motor("Y", 4)
            arm.trim_motor("Z", -1)
            arm.trim_motor("Z", 1)
            assert arm.motor_steps == dict(X=-1, Y=4, Z=0)
            assert not arm.ready
            arm.initialize(reference_confirmed=True, shoulder_scan=teach, center=teach,
                           pair=teach, teach_pair=teach)
            assert not any("M18" in l for _, l in trace)
            assert arm.ready and not any(arm.motor_steps.values())
            with pytest.raises(ValueError):
                arm.trim_motor("Z", 1)
            arm.trim_motor("X", -1)
            assert arm.position.y < 0
            arm.trim_motor("X", 1)
            assert arm.position == cfg.reference
            point = Point(160, 80, -7)
            arm.jog(point)
            for axis in "XYZ":
                arm.trim_motor(axis, 1)
                if axis == "Z":
                    assert arm.position.z == -6.9975
                arm.trim_motor(axis, -1)
                assert arm.position == point
            arm.trim_motor("X", 16)
            arm.jog(point)
            assert arm.trim_origin is None
            assert not any(arm.motor_steps.values())
        finally:
            peer.close()


@pytest.mark.parametrize("shoulder, elbow, joint, reason", [
    ((374, 323), (710, 750), "Плечо", "ширина зоны 720 микрошагов, при обучении 697 (разница +23, допуск ±4)"),
    ((411, 309), (710, 750), "Плечо", "поправка нуля +81 микрошагов при допуске ±80"),
    ((330, 390), (707, 669), "Локоть", "ширина зоны 1460 микрошагов, при обучении 1376"),
])
def test_rejected_optical_measurement_reports_reason(firmware, shoulder, elbow, joint, reason):
    with subprocess.Popen([firmware, "all"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            transport = SerialTransport(peer, timeout=1)
            arm = ScaraArm(chess.Board(None), ScaraConfig(), transport)
            arm.home_edges = (shoulder, elbow)
            with pytest.raises(JointSearchError) as failure:
                arm.initialize(reference_confirmed=True, shoulder_scan=True, center=True, pair=True)
            assert joint in str(failure.value) and reason in str(failure.value)
            assert arm.faulted and not arm.ready
            assert arm.home_edges == (shoulder, elbow)
        finally:
            peer.close()


@pytest.mark.parametrize("shift", [0, 4, 5, -5])
def test_elbow_double_scan(firmware, shift):
    with subprocess.Popen([firmware, "replay", str(shift)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        peer = SketchSerial(process)
        try:
            lines = []
            transport = SerialTransport(peer, timeout=1, trace=lambda d, l: lines.append(l))
            arm = ScaraArm(chess.Board(None), ScaraConfig(), transport)
            arm.home_edges = ((330, 390), (707, 669))
            if abs(shift) <= 4:
                arm.initialize(reference_confirmed=True, shoulder_scan=True, center=True, pair=True)
                assert arm.ready
                assert [l for l in lines if l.startswith("EHOME")] == [f"EHOME {629-shift} {775+shift}"]
            else:
                with pytest.raises(JointSearchError, match="расхождение 5 при допуске 4"):
                    arm.initialize(reference_confirmed=True, shoulder_scan=True, center=True, pair=True)
                assert arm.faulted and not arm.ready
                assert not any(l.startswith(("EHOME", "SHOME")) for l in lines)
            assert lines.count("ERETRY 28 92") == 1
            assert arm.home_edges == ((330, 390), (707, 669))
        finally:
            peer.close()
