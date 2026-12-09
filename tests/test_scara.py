from dataclasses import replace

import chess
import pytest

from src.robot.arm import ActionStatus, MovePiece
from src.robot.move_planner import plan_move
from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import Point, ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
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
