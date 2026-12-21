from collections import deque
from dataclasses import replace

import chess
import cv2
import numpy as np
import pytest

from src.common.squares import square_to_image_rc
from src.common.models import BoardObservation
from src.chess_core.move_detector import DetectionStatus
from src.controller.game_controller import GameState
from src.controller.workbench_game import TrainingEngine, WorkbenchGame
from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import PieceHeights, ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import SerialTransport
from src.robot.workbench_settings import CameraSettings, GameSettings, WorkbenchSettings
from src.vision.board_transform import save_calibration
from src.vision.camera import FrameSource


def test_profile_roundtrip_keeps_geometry_camera_paths_and_game(tmp_path):
    profile = WorkbenchSettings(
        ScaraConfig(min_z=-100, travel_z=-3, grip_angle=69, open_angle=95,
                    piece_heights={"p": PieceHeights(36, -65, -62)},
                    slots={"queen": (120, 110)}, reserve={"queen": "Q"}),
        str(tmp_path / "карта.json"),
        CameraSettings(index=2, corners="corners.json", empty_photo="empty.png", calibrated_index=2,
                       options={"align_frames": True, "fit_start": True}),
        GameSettings(mode="robot", robot_color=chess.WHITE),
    )
    path = tmp_path / "settings.local"
    profile.save(path)
    assert WorkbenchSettings.load(tmp_path, path) == profile
    replace(profile, map_path="new.json").save(path)
    assert WorkbenchSettings.load(tmp_path, path).map_path == "new.json"


def test_training_engine_prefers_mate_without_changing_original_position():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    starting = board.fen()
    move = TrainingEngine().choose_move(board)
    assert board.fen() == starting
    board.push(move)
    assert board.is_checkmate()


def test_training_engine_does_not_trade_a_queen_for_a_defended_pawn():
    board = chess.Board("k3r3/8/8/4p3/8/8/4Q3/6K1 w - - 0 1")
    assert board.parse_san("Qxe5")
    assert TrainingEngine().choose_move(board) != board.parse_san("Qxe5")
    assert not board.move_stack


@pytest.mark.parametrize("color", [chess.BLACK, chess.WHITE])
def test_undo_restores_before_human_turn_and_preserves_opening(color):
    session = WorkbenchGame(GameSettings(robot_color=color), CameraSettings())
    if color == chess.WHITE:
        session.advance()
    initial = session.game.board.fen()
    assert not session.can_undo_turn
    session.advance("Nf6" if color else "Nf3")
    assert session.can_undo_turn
    session.undo_turn()
    assert session.game.board.fen() == initial
    with pytest.raises(ValueError):
        session.undo_turn()
    session.close()


def test_existing_default_arm_map_is_available_without_setting_a_path(tmp_path):
    board_map = tmp_path / "data" / "scara-board.json"
    board_map.parent.mkdir()
    board_map.touch()
    assert WorkbenchSettings.load(tmp_path, tmp_path / "workbench.local").map_path == str(board_map)


def test_legacy_firmware_can_use_defaults_but_rejects_an_explicit_angle():
    class LegacyFirmware(EmulatedSerial):
        def _execute(self, command):
            return "DONE M115 SCARA-USB/1" if command == "M115" else super()._execute(command)

    config = ScaraConfig()
    peer = LegacyFirmware(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    with pytest.raises(ValueError, match="пределы SG90"):
        arm.set_gripper(close=True, angle=70)
    assert "M3 T70" not in peer.commands and arm.ready
    arm.set_gripper(close=True)
    assert peer.servo_angle == 65
    arm.close()


def test_camera_promotion_can_be_selected_only_when_it_matches_the_latest_frame():
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    game = WorkbenchGame(GameSettings(), CameraSettings())
    confidence = {chess.square_name(s): 1.0 for s in chess.SQUARES}

    def observe(position, changed=()):
        occupied = {chess.square_name(s): bool(position.piece_at(s)) for s in chess.SQUARES}
        return BoardObservation(occupied, confidence, True, frozenset(changed))

    before = observe(board)
    next_board = board.copy()
    next_board.push_uci("a7a8q")
    after = observe(next_board, ("a7", "a8"))
    assert game._detect(board, before, after, 0.9).status is DetectionStatus.AMBIGUOUS
    game.explicit_move = chess.Move.from_uci("a7a8n")
    assert game._detect(board, before, after, 0.9).move == game.explicit_move
    assert game._detect(board, before, before, 0.9).status is DetectionStatus.INVALID


@pytest.mark.parametrize("mode, confirm", [("camera", False), ("robot", False), ("robot", True)])
def test_camera_game_verifies_human_and_robot_moves_from_fresh_board_frames(mode, confirm, tmp_path, monkeypatch):
    def frame(board):
        image = np.full((320, 320, 3), 145, dtype=np.uint8)
        if board is not None:
            for square in board.piece_map():
                row, col = square_to_image_rc(chess.square_name(square))
                cv2.circle(image, (col * 40 + 20, row * 40 + 20), 11, (240, 240, 240), -1)
        return image

    class Replay(FrameSource):
        def __init__(self):
            super().__init__()
            self.images = deque()

        def add(self, board):
            self.images.extend([frame(board)] * 4)

        def _read_image(self):
            return self.images.popleft() if self.images else None

        def request_stop(self):
            pass

    source = Replay()
    monkeypatch.setattr("src.controller.workbench_game.LiveCameraFrames", lambda index: source)
    monkeypatch.setattr(TrainingEngine, "choose_move", lambda self, board: chess.Move.from_uci("e7e5"))
    corners = tmp_path / "board.json"
    empty = tmp_path / "empty.png"
    save_calibration([(0, 320), (320, 320), (320, 0), (0, 0)], (320, 320), corners)
    cv2.imwrite(str(empty), frame(None))

    config = ScaraConfig(
        min_z=-100, grip_angle=70, open_angle=92,
        piece_heights={"p": PieceHeights(35, -72, -70)},
    )
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    game = WorkbenchGame(GameSettings(mode=mode), CameraSettings(
        corners=str(corners), empty_photo=str(empty), min_confidence=0.5,
    ), arm if mode == "robot" else None, confirm_moves=confirm)
    board = chess.Board()
    try:
        source.add(board)
        assert game.advance() is GameState.WAIT_HUMAN
        board.push_uci("e2e4")
        source.add(board)
        if confirm:
            before = list(peer.commands)
            assert game.advance() is GameState.AWAIT_APPROVAL
            assert "e7e5" in game.instructions[0]
            source.add(chess.Board())
            assert game.advance(approve_robot=True) is GameState.AWAIT_APPROVAL
            assert game.controller.problem_squares == {"e2", "e4"}
            assert peer.commands == before
            source.add(board)
        board.push_uci("e7e5")
        source.add(board)
        if mode == "camera":
            assert game.advance() is GameState.VERIFY_ROBOT
            assert [move.uci() for move in game.game.history] == ["e2e4"]
        assert game.advance(approve_robot=confirm) is GameState.WAIT_HUMAN
        assert game.game.board.fen() == board.fen()
        assert not game.instructions
        with pytest.raises(ValueError):
            game.undo_turn()
        if mode == "robot":
            assert "M3 T70" in peer.commands and "M5 T92" in peer.commands
            assert any(command.startswith("G1 ") and "Z-72.000" in command for command in peer.commands)
            assert peer.position == config.reference
    finally:
        game.close()
        arm.close()


def test_typed_game_automatic_white_then_manual_capture(monkeypatch):
    config = ScaraConfig(wait_xyz=(250, 45, -5), wait_branch=-1)
    peer = EmulatedSerial(config)
    arm = ScaraArm(chess.Board(), config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    session = WorkbenchGame(GameSettings(mode="manual_robot", robot_color=chess.WHITE), CameraSettings(), arm)
    moves = iter(["e2e4", "e4d5"])
    monkeypatch.setattr(session.engine, "choose_move", lambda board: board.parse_uci(next(moves)))
    try:
        assert session.advance() is GameState.WAIT_HUMAN, session.controller.error
        assert arm.branch == -1
        assert (arm.position.x, arm.position.y, arm.position.z) == config.wait_xyz
        before = list(peer.commands)
        assert session.advance("d7d5") is GameState.AWAIT_MANUAL
        assert session.advance() is GameState.AWAIT_MANUAL
        assert session.advance(approve_robot=True) is GameState.WAIT_HUMAN
        assert peer.commands == before
        assert session.game.board.peek().uci() == "e4d5"
    finally:
        session.close()


def test_typed_capture_parks_once_after_both_transfers(monkeypatch):
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("d7d5")
    config = ScaraConfig(slots={"taken": (120, 110)}, wait_xyz=(250, 45, -5), wait_branch=1)
    peer = EmulatedSerial(config)
    arm = ScaraArm(board, config, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    settings = GameSettings(mode="manual_robot", robot_color=chess.WHITE, fen=board.fen())
    session = WorkbenchGame(settings, CameraSettings(), arm)
    monkeypatch.setattr(session.engine, "choose_move", lambda position: position.parse_san("exd5"))
    try:
        assert session.advance() is GameState.WAIT_HUMAN, (session.instructions, session.controller.error)
        assert not session.controller.free_slots
        assert len(arm.log) == 2
        assert sum("X250.000 Y45.000 Z-5.000" in command for command in peer.commands) == 1
        assert arm.position.z == -5
    finally:
        session.close()
