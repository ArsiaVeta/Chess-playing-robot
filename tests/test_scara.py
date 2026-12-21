from dataclasses import replace
import math

import chess
import pytest

from src.robot.arm import ActionStatus, MovePiece
from src.robot.move_planner import plan_move
from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import BoardCalibration, Point, ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.scara_geometry import joint_angles
from src.robot.serial_transport import ProtocolError, SerialTransport


@pytest.mark.parametrize("fen,uci,reserve", [
    (chess.STARTING_FEN, "e2e4", {}),
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", {}),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", {}),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", {}),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", {}),
    ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q", {"queen": chess.Piece.from_symbol("Q")}),
])
def test_actions_use_completed_commands_and_match_expected_board(fen, uci, reserve):
    board = chess.Board(fen)
    config = ScaraConfig(slots={"taken": (-177.5, 105), "pawn": (-177.5, 140), "queen": (-177.5, 175)})
    peer = EmulatedSerial(config)
    arm = ScaraArm(board, config, SerialTransport(peer), reserve=reserve)
    arm.initialize(reference_confirmed=True)
    move = chess.Move.from_uci(uci)
    plan = plan_move(board, move, capture_slots=("taken", "pawn"), reserve=reserve)
    for action in plan.actions:
        assert arm.execute(action).success
    board.push(move)
    assert arm.pieces == board.piece_map()
    assert peer.position == config.reference
    assert peer.enabled
    for index, command in enumerate(peer.commands):
        if command != "M115" and command != "M400":
            assert peer.commands[index + 1] == "M400"
    arm.close()
    assert not peer.enabled and peer.closed


@pytest.mark.parametrize("problem", ["reference", "x", "z", "branch", "shoulder", "elbow"])
def test_m114_blocks_motion_on_controller_state_disagreement(problem):
    class WrongPose(EmulatedSerial):
        def _execute(self, command):
            line = super()._execute(command)
            if command == "M114" and self.reference_known:
                if problem == "reference":
                    return "POS UNKNOWN"
                fields = line.split()
                index, wrong = {
                    "x": (1, "X314.01"), "z": (3, "Z-0.1"), "branch": (4, "B1"),
                    "shoulder": (6, "-360.00"), "elbow": (8, "0.5")
                }[problem]
                fields[index] = wrong
                return " ".join(fields)
            return line

    config = ScaraConfig()
    peer = WrongPose(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.transport.probe()
    assert arm.verify_position() is None
    arm.initialize(reference_confirmed=True)
    with pytest.raises(ProtocolError):
        arm.verify_position()
    assert not peer.enabled and arm.faulted and peer.commands[-1] == "M18"
    with pytest.raises(RuntimeError):
        arm.jog(Point(200, 60, -5))


class ReplySerial:
    def __init__(self, reply):
        self.reply = bytearray(reply)
        self.writes = []

    def write(self, data):
        self.writes.append(data)
        return len(data)

    def read(self, size):
        chunk = bytes(self.reply[:size])
        del self.reply[:size]
        return chunk


@pytest.mark.parametrize("reply", [
    b"ok\n", b"ERR Move outside limits\n", b"started\n", b"DONE M115 SCARA-USB/1\n",
])
def test_errors_and_acknowledgements_cannot_count_as_completed_motion(reply):
    peer = ReplySerial(reply)
    transport = SerialTransport(peer, timeout=0.002)
    with pytest.raises((OSError, TimeoutError)):
        transport.command("G1 X0 Y200 Z0 F20")
    assert transport.faulted
    assert peer.writes == [b"G1 X0 Y200 Z0 F20\rM400\r", b"\x00\rM18\r"]
    with pytest.raises(ProtocolError):
        transport.command("M3")
    assert len(peer.writes) == 2


@pytest.mark.parametrize("cut", range(1, len(b"G1 X0 Y200 Z0 F20\rM400\r")))
@pytest.mark.parametrize("stop_write_limit", [None, 1, 2])
def test_short_write_discards_fragment_and_stops_axes(cut, stop_write_limit):
    class ShortWriteSerial(EmulatedSerial):
        interrupt_next = False

        def write(self, data):
            if self.interrupt_next:
                self.interrupt_next = False
                super().write(data[:cut])
                return cut
            if stop_write_limit is not None:
                data = data[:stop_write_limit]
            return super().write(data)

    config = ScaraConfig()
    peer = ShortWriteSerial(config)
    transport = SerialTransport(peer, timeout=0.01)
    # Bypass fault injection while setting the initial state.
    EmulatedSerial.write(peer, b"G92\rM17\r")
    peer._response.clear()
    assert peer.enabled
    before = len(peer.commands)
    peer.interrupt_next = True
    with pytest.raises(ProtocolError, match="Incomplete write"):
        transport.command("G1 X0 Y200 Z0 F20")
    received = peer.commands[before:]
    assert received[-1] == "M18"
    assert not any("M4M18" in command for command in received)
    assert not peer.enabled
    assert not peer.reference_known
    assert transport.faulted
    # A fragment ending before the first terminator must never become a move.
    if cut <= len(b"G1 X0 Y200 Z0 F20"):
        assert peer.position == config.reference
    with pytest.raises(ProtocolError, match="recovery"):
        transport.command("M17")


def test_probe_rejects_old_firmware():
    transport = SerialTransport(ReplySerial(b"!!\n"), timeout=0.01)
    with pytest.raises(ProtocolError):
        transport.probe()


def test_mid_action_timeout_preserves_logical_state_and_latches_stop():
    config = ScaraConfig()
    peer = EmulatedSerial(config)
    transport = SerialTransport(peer, timeout=0.002)
    board = chess.Board()
    arm = ScaraArm(board, config, transport)
    arm.initialize(reference_confirmed=True)
    normal_write = peer.write

    def lose_grip_reply(data):
        count = normal_write(data)
        if data.startswith(b"M3\r"):
            peer._response.clear()
        return count

    peer.write = lose_grip_reply
    action = MovePiece(chess.E2, chess.E4)
    result = arm.execute(action)
    assert result.status is ActionStatus.TIMEOUT
    assert arm.pieces == board.piece_map()
    assert peer.position.z == config.grip_z
    assert not peer.enabled
    sent = len(peer.commands)
    assert arm.execute(action).status is ActionStatus.EMERGENCY_STOP
    assert len(peer.commands) == sent


def test_entire_path_is_validated_before_any_motion():
    config = ScaraConfig(square_size=100)
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    count = len(peer.commands)
    assert arm.execute(MovePiece(chess.A2, chess.A4)).status is ActionStatus.INVALID
    assert len(peer.commands) == count


def test_geometry_and_reference_confirmation():
    config = ScaraConfig.from_file("config/scara.example.toml")
    assert config.square(chess.A8, 0) == Point(122.5, 35, 0)
    assert config.square(chess.H1, 0) == Point(-122.5, 280, 0)
    with pytest.raises(ValueError):
        config.check_segment(Point(20, 0, 0), Point(-20, 0, 0))
    with pytest.raises(ValueError):
        replace(config, timeout=float("nan"))
    arm = ScaraArm(chess.Board(), config, SerialTransport(EmulatedSerial(config)))
    with pytest.raises(ValueError):
        arm.initialize()


@pytest.fixture
def calibrated_arm_config():
    return ScaraConfig(board_calibration=BoardCalibration(
        Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0)
    ))


def test_inverse_branches_and_reference_switch_for_board_moves(calibrated_arm_config):
    config = calibrated_arm_config
    h8 = config.square(chess.H8, 0)
    for branch, expected in ((-1, (141.71, -135.58)), (1, (-1.01, 135.58))):
        shoulder, elbow = joint_angles(h8.x, h8.y, config.link1, config.link2, branch)
        assert tuple(map(math.degrees, (shoulder, elbow))) == pytest.approx(expected, abs=0.02)
        assert (
            config.link1 * math.cos(shoulder) + config.link2 * math.cos(shoulder + elbow),
            config.link1 * math.sin(shoulder) + config.link2 * math.sin(shoulder + elbow),
        ) == pytest.approx((h8.x, h8.y))
    peer = EmulatedSerial(config)
    trace = []
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer, trace=lambda *line: trace.append(line)))
    arm.initialize(reference_confirmed=True)
    arm.move_above(config.square(chess.A8, 0))
    assert arm.branch == -1
    arm.move_above(h8)
    assert arm.branch == peer.branch == 1
    assert peer.position == h8
    assert [line for line in peer.commands if line.startswith("G1")][-2:] == [
        "G1 X314.000 Y0.000 Z0.000 F50.000",
        "G1 X40.000 Y112.000 Z0.000 F50.000 B1",
    ]
    arm.transport.command("M114")
    assert ("RX", "POS X40.000 Y112.000 Z0.000 B1 SHOULDER -1.01 ELBOW 135.58") in trace
    arm.move_above(config.square(chess.A8, 0))
    assert arm.branch == peer.branch == -1


def test_firmware_rejects_branch_change_from_bent_pose(calibrated_arm_config):
    config = calibrated_arm_config
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    start = arm.move_above(config.square(chess.A8, 0))
    with pytest.raises(ProtocolError, match="requires straight reference"):
        arm.transport.command("G1 X40 Y112 B1")
    assert peer.position == start
    assert peer.branch == -1


def test_manual_branch_respects_joint_limits_without_falling_back():
    config = ScaraConfig(elbow_limits=(0, 170))
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    target = replace(config.reference, x=config.reference.x - 0.5)
    sent = len(peer.commands)
    with pytest.raises(ValueError, match="Локоть"):
        arm.jog(target, branch=-1)
    assert len(peer.commands) == sent
    assert arm.jog(target) == target
    assert arm.branch == peer.branch == 1


def test_joint_limits_check_the_whole_path_before_motion(calibrated_arm_config):
    config = replace(calibrated_arm_config, shoulder_limits=(-20, 20))
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    assert "M665 X-20 Y20" in peer.commands
    h8 = config.square(chess.H8, 0)
    config.check_joint_path(h8, h8, 1)
    before = len(peer.commands)
    with pytest.raises(ValueError, match="Первое плечо"):
        arm.move_above(h8)
    assert peer.commands[before:] == []
    with pytest.raises(ProtocolError, match="path exceeds joint limits"):
        arm.transport.command("G1 X40 Y112 F5 B1")
    assert peer.position == config.reference and peer.branch == -1


def test_post_checks_intermediate_links_and_switches_to_clear_branch(calibrated_arm_config):
    config = replace(calibrated_arm_config, posts={"стойка": (0, 100, 8, "first"),
                                                   "ось": (0, 0, 25, "second")})
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    h8 = config.square(chess.H8, 0)
    for point in (config.reference, h8):
        config.check_joint_path(point, point, -1)
    with pytest.raises(ValueError, match="стойка"):
        config.check_joint_path(config.reference, h8, -1)
    assert arm.move_above(h8) == h8
    assert arm.branch == 1


def test_legacy_firmware_never_receives_a_move_requiring_a_branch_switch(calibrated_arm_config):
    class LegacySerial(EmulatedSerial):
        def _execute(self, command):
            if command == "M115":
                return "DONE M115 SCARA-USB/1"
            return super()._execute(command)

    config = calibrated_arm_config
    peer = LegacySerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    before = len(peer.commands)
    with pytest.raises(ValueError, match="Обновите прошивку"):
        arm.move_above(config.square(chess.H8, 0))
    assert peer.commands[before:] == []


def test_link_lengths_are_set_and_verified_before_enabling_motors():
    config = ScaraConfig(link1=151.125, link2=164.384)
    peer = EmulatedSerial(ScaraConfig())
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    assert peer.commands == [
        "M115", "M18", "M400", "M669 X151.125 Y164.384", "M400", "M115",
        "M665", "M400", "G92", "M400", "M17", "M400",
    ]
    assert arm.transport.link_lengths == (151.125, 164.384)
    assert arm.position == peer.position == Point(315.509, 0, 0)
    target = Point(315.0, 10, 0)
    assert arm.move_above(target) == peer.position == target
    with pytest.raises(ProtocolError, match="axes disabled"):
        arm.transport.command("M669 X153 Y161")


@pytest.mark.parametrize("fail", ["unsupported", "ignored"])
def test_unconfirmed_firmware_geometry_is_rejected_before_motor_enable(fail):
    class UnconfirmedGeometry(EmulatedSerial):
        def _execute(self, command):
            if command == "M115" and fail == "unsupported":
                return super()._execute(command).replace("CAP SCARA_GEOMETRY_CONFIG\n", "")
            if command.startswith("M669 "):
                return None
            return super()._execute(command)

    config = ScaraConfig(link1=151, link2=164)
    peer = UnconfirmedGeometry(ScaraConfig())
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    with pytest.raises(ValueError, match="Обновите прошивку" if fail == "unsupported" else "не подтвердила"):
        arm.initialize(reference_confirmed=True)
    assert "G92" not in peer.commands and "M17" not in peer.commands


def test_teaching_keeps_height_even_through_reference(calibrated_arm_config):
    config = calibrated_arm_config
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    arm.move_to(config.square(chess.A8, -8))
    before = len(peer.commands)
    target = config.square(chess.H8, -3)
    plan = arm.plan_move_above(target, keep_z=True)
    assert [item.position for item in plan] == [Point(314, 0, -8), Point(40, 112, -8)]
    assert len(peer.commands) == before
    assert arm.move_above(target, keep_z=True) == Point(40, 112, -8)
    assert peer.branch == 1
    assert [cmd for cmd in peer.commands[before:] if cmd.startswith("G1")] == [item.wire for item in plan]
    assert arm.move_above(target).z == config.travel_z
