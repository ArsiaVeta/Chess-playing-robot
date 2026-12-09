from contextlib import nullcontext

import chess
import cv2
import numpy as np
import pytest

from src.chess_core.game import ChessGame
from src.common.squares import square_to_image_rc
from src.controller import camera_demo
from src.controller.camera_demo import ManualRobotTurn, build_parser
from src.controller.game_controller import GameController, GameState
from src.robot.mock_arm import MockArm
from src.vision.board_vision import BoardVision
from src.vision.camera import FrameSource


def image(pieces):
    board = np.full((320, 320, 3), 145, dtype=np.uint8)
    for square, piece in pieces.items():
        row, col = square_to_image_rc(chess.square_name(square))
        value = 240 if piece.color else 30
        cv2.circle(board, (col * 40 + 20, row * 40 + 20), 11, (value,) * 3, -1)
    return board


class PhysicalBoard(FrameSource):
    def __init__(self, board):
        super().__init__()
        self.pieces = board.piece_map()
        self.available = True

    def _read_image(self):
        return image(self.pieces) if self.available else None


class CaptureEngine:
    def __init__(self):
        self.calls = 0

    def choose_move(self, board):
        self.calls += 1
        return chess.Move.from_uci("c5d4")


@pytest.mark.parametrize("retry", [False, True])
def test_real_vision_manual_capture_and_retry(retry):
    game = ChessGame("4k3/8/8/2p5/8/8/3P4/4K3 w - - 0 1")
    arm = MockArm(game.board)
    source = PhysicalBoard(game.board)
    engine = CaptureEngine()
    prompts = []

    def move_real_pieces(message):
        # Enter must happen before the observer sees the robot's new position.
        assert len(game.history) == 1
        assert source.pieces != arm.pieces
        prompts.append(message)
        source.pieces = dict(arm.pieces)
        source.available = not retry

    manual = ManualRobotTurn(game, arm, prompt=move_real_pieces, output=lambda text: None)
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])
    with BoardVision(source, corners, (320, 320), image({})) as vision:
        controller = GameController(
            game, vision, engine, arm, min_confidence=0.5,
            capture_slots=("taken",),
            before_robot_move=manual.before, after_robot_move=manual.after,
        )
        assert controller.step() is GameState.WAIT_HUMAN
        source.pieces[chess.D4] = source.pieces.pop(chess.D2)
        assert controller.step() is (GameState.VERIFY_ROBOT if retry else GameState.WAIT_HUMAN)
        if retry:
            assert len(game.history) == 1
            assert controller.step() is GameState.VERIFY_ROBOT
            source.available = True
            assert controller.step() is GameState.WAIT_HUMAN
        assert [move.uci() for move in game.history] == ["d2d4", "c5d4"]
        assert game.board.piece_map() == arm.pieces == source.pieces
        assert arm.captured == {"taken": chess.Piece.from_symbol("P")}
        assert len(prompts) == engine.calls == 1
        assert len(arm.log) == 2


def test_cli_accepts_experimental_confidence():
    args = build_parser().parse_args(["--empty", "empty.png", "--min-confidence", "0.5"])
    assert args.min_confidence == 0.5

def test_recorded_reply_advances_only_after_confirmation():
    from src.controller.camera_demo import RecordedReply, RecordedRobotTurn

    game = ChessGame()
    game.push("e2e4")
    arm = MockArm(game.board)
    engine = RecordedReply("d7d5")
    assert engine.choose_move(game.board) == chess.Move.from_uci("d7d5")
    assert not arm.log

    events = []

    class Clip:
        def advance_to(self, seconds):
            events.append(("seek", seconds))

    manual = RecordedRobotTurn(game, arm, Clip(), 9.03, prompt=lambda _: events.append("enter"))
    manual.after(None)
    assert events == ["enter", ("seek", 9.03)]


def test_recorded_reply_must_be_legal():
    from src.controller.camera_demo import RecordedReply

    with pytest.raises(ValueError, match="невозможен"):
        RecordedReply("d7d5").choose_move(chess.Board())


def test_board_vision_controller_with_emulated_usb_arm():
    from src.robot.scara_arm import ScaraArm
    from src.robot.scara_config import ScaraConfig
    from src.robot.scara_emulator import EmulatedSerial
    from src.robot.serial_transport import SerialTransport

    game = ChessGame("4k3/8/8/2p5/8/8/3P4/4K3 w - - 0 1")
    config = ScaraConfig(slots={"taken": (-177.5, 105)})
    peer = EmulatedSerial(config)
    arm = ScaraArm(game.board, config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    source = PhysicalBoard(game.board)

    def enter(message):
        assert len(game.history) == 1
        source.pieces = dict(arm.pieces)

    manual = ManualRobotTurn(game, arm, prompt=enter, output=lambda text: None)
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])
    with BoardVision(source, corners, (320, 320), image({})) as vision:
        controller = GameController(
            game, vision, CaptureEngine(), arm, min_confidence=0.5,
            capture_slots=("taken",), before_robot_move=manual.before, after_robot_move=manual.after,
        )
        assert controller.step() is GameState.WAIT_HUMAN
        source.pieces[chess.D4] = source.pieces.pop(chess.D2)
        assert controller.step() is GameState.WAIT_HUMAN, controller.error
        assert [move.uci() for move in game.history] == ["d2d4", "c5d4"]
        assert game.board.piece_map() == arm.pieces == source.pieces
        assert peer.position == config.reference
    arm.close()



@pytest.mark.parametrize("arm_mode", ["mock", "scara"])
def test_live_demo_handles_stable_mismatch_after_robot_move(arm_mode, monkeypatch):
    fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
    start = chess.Board(fen)
    source = PhysicalBoard(start)
    source.pieces.pop(chess.E2)
    corners = np.float32([(0, 320), (320, 320), (320, 0), (0, 0)])

    monkeypatch.setattr(camera_demo, "LiveCameraFrames", lambda index: source)
    monkeypatch.setattr(camera_demo.EngineConfig, "from_file", lambda path: None)
    monkeypatch.setattr(
        camera_demo, "StockfishEngine", lambda config: nullcontext(camera_demo.RecordedReply("e2e4"))
    )
    monkeypatch.setattr(
        camera_demo.SerialTransport, "open",
        lambda config: camera_demo.SerialTransport(camera_demo.EmulatedSerial(config)),
    )
    monkeypatch.setattr(
        camera_demo, "vision_from_inputs",
        lambda source, args, options: BoardVision(source, corners, (320, 320), image({})),
    )

    def check_controller(controller, *, video):
        assert video is None
        assert controller.step() is GameState.WAIT_HUMAN
        assert not controller.has_reference
        assert not controller.arm.log

        source.pieces = start.piece_map()
        expected = GameState.ERROR if arm_mode == "scara" else GameState.VERIFY_ROBOT
        assert controller.step() is expected
        assert not controller.game.history
        assert len(controller.arm.log) == 1

        if expected is GameState.ERROR:
            assert controller.error.startswith("VERIFY_ROBOT:")
            assert "Observed position does not match" in controller.error
        else:
            assert controller.step() is GameState.VERIFY_ROBOT
            assert not controller.game.history
            moved = start.copy()
            moved.push_uci("e2e4")
            source.pieces = moved.piece_map()
            expected = GameState.WAIT_HUMAN

        assert controller.step() is expected
        assert len(controller.arm.log) == 1
        return 0

    monkeypatch.setattr(camera_demo, "run_session", check_controller)
    assert camera_demo.main([
        "--empty", "empty.png", "--fen", fen, "--robot-color", "white", "--min-confidence", "0.5",
        "--arm", arm_mode, "--scara-config", "config/scara.example.toml", "--confirm-reference",
    ]) == 0
