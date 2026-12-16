import chess
import pytest

from src.chess_core.game import ChessGame
from src.chess_core.move_detector import DetectionStatus, MoveDetection
from src.common.models import BoardObservation
from src.controller.game_controller import GameController, GameState
from src.robot.arm import ActionStatus, MovePiece
from src.robot.mock_arm import MockArm


class FakeVision:
    def __init__(self, arm):
        self.arm = arm
        self.stable = True
        self.hidden_square = None
        self.confidence = 1.0
        self.reference = None
        self.confirmed = []
        self.timeouts = []
        self.report_changes = True

    def get_initial_observation(self, *, timeout):
        return self._capture(timeout, reference=None)

    def get_observation(self, *, timeout):
        assert self.reference is not None
        return self._capture(timeout, self.reference)

    def _capture(self, timeout, reference):
        self.timeouts.append(timeout)
        if not self.stable:
            raise TimeoutError("No stable frame")
        self._candidate = {
            square: piece for square, piece in self.arm.pieces.items()
            if square != self.hidden_square
        }
        occupied = {chess.square_name(s): s in self._candidate for s in chess.SQUARES}
        changed = frozenset(
            chess.square_name(s) for s in chess.SQUARES
            if reference is not None and self.report_changes
            and reference.get(s) != self._candidate.get(s)
        )
        self._observation = BoardObservation(
            occupied, dict.fromkeys(occupied, self.confidence), True, changed
        )
        return self._observation

    def confirm_observation(self, observation):
        assert observation is self._observation
        self.reference = self._candidate
        self.confirmed.append(observation)


class ScriptedEngine:
    def __init__(self, *moves):
        self.moves = iter(moves)
        self.positions = []

    def choose_move(self, board):
        self.positions.append(board.fen())
        return chess.Move.from_uci(next(self.moves))


def test_complete_fools_mate_with_vision_and_arm():
    game = ChessGame()
    arm = MockArm(game.board)
    engine = ScriptedEngine("e7e5", "d8h4")
    vision = FakeVision(arm)
    controller = GameController(game, vision, engine, arm)
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.last_detection.status is DetectionStatus.NO_MOVE

    arm.pieces[chess.F3] = arm.pieces.pop(chess.F2)
    assert controller.step() is GameState.WAIT_HUMAN
    assert arm.pieces == game.board.piece_map()
    arm.pieces[chess.G4] = arm.pieces.pop(chess.G2)
    assert controller.step() is GameState.FINISHED
    assert [move.uci() for move in game.history] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    assert game.outcome.termination is chess.Termination.CHECKMATE
    assert arm.pieces == game.board.piece_map()
    assert controller.step() is GameState.FINISHED
    assert len(arm.log) == 2
    assert [frame.changed_squares for frame in vision.confirmed] == [
        set(), {"f2", "f3"}, {"e7", "e5"}, {"g2", "g4"}, {"d8", "h4"}
    ]


def test_human_observation_timeout_can_be_retried():
    game = ChessGame()
    arm = MockArm(game.board)
    vision = FakeVision(arm)
    engine = ScriptedEngine("e7e5")
    controller = GameController(game, vision, engine, arm, observation_timeout=3)
    controller.step()
    arm.pieces[chess.E4] = arm.pieces.pop(chess.E2)
    vision.stable = False
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.error is None
    assert controller.last_observation_timeout == "No stable frame"
    assert not game.history and not engine.positions and not arm.log
    assert len(vision.confirmed) == 1
    assert vision.timeouts == [3, 3]
    vision.stable = True
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.last_observation_timeout is None
    assert [move.uci() for move in game.history] == ["e2e4", "e7e5"]


def test_empty_changes_cannot_confirm_human_move():
    game = ChessGame()
    arm = MockArm(game.board)
    vision = FakeVision(arm)
    controller = GameController(game, vision, ScriptedEngine(), arm)
    controller.step()
    arm.pieces[chess.E4] = arm.pieces.pop(chess.E2)
    vision.report_changes = False
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.last_detection.status is DetectionStatus.INVALID
    assert not game.history
    assert len(vision.confirmed) == 1


def test_partial_capture_failure_keeps_logical_position_and_stops():
    class FailingArm(MockArm):
        def execute(self, action):
            if isinstance(action, MovePiece):
                self.fail_next(ActionStatus.GRIP_FAILURE)
            return super().execute(action)

    game = ChessGame("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    arm = FailingArm(game.board)
    controller = GameController(
        game, FakeVision(arm), ScriptedEngine("e4d5"), arm,
        robot_color=chess.WHITE, capture_slots=("taken",), allow_manual_reply=True,
    )
    assert controller.step() is GameState.ERROR
    assert "GRIP_FAILURE" in controller.error
    assert game.board.piece_at(chess.D5) == chess.Piece.from_symbol("p")
    assert chess.D5 not in arm.pieces
    assert not game.history
    assert controller.step() is GameState.ERROR
    assert len(arm.log) == 2


@pytest.mark.parametrize("blocked", ["slot", "trajectory"])
def test_manual_reply_on_preflight_failure_waits_for_exact_camera_changes(blocked):
    game = ChessGame("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    arm = MockArm(game.board)
    vision = FakeVision(arm)
    engine = ScriptedEngine("e4d5")

    def preflight(plan):
        assert blocked == "trajectory"
        raise ValueError("Недоступная траектория")

    slots = ("taken",) if blocked == "trajectory" else ()
    controller = GameController(
        game, vision, engine, arm, robot_color=chess.WHITE, capture_slots=slots,
        preflight=preflight, require_approval=True, allow_manual_reply=True,
    )
    assert controller.step() is GameState.AWAIT_MANUAL
    assert controller.proposal is None and controller.manual_reason
    assert controller.pending_move.uci() == "e4d5"
    assert controller.step(approve_robot=True) is GameState.AWAIT_MANUAL
    assert controller.problem_squares == {"e4"}
    arm.pieces[chess.D5] = arm.pieces.pop(chess.E4)
    vision.report_changes = False
    assert controller.step() is GameState.AWAIT_MANUAL
    assert controller.problem_squares == {"d5", "e4"}
    vision.report_changes = True
    assert controller.step() is GameState.WAIT_HUMAN
    assert not arm.log and not controller.problem_squares and not controller.manual_reason
    assert controller.free_slots == slots
    assert len(engine.positions) == len(game.history) == 1
    assert controller.pending_move is None


def test_illegal_engine_move_cannot_be_confirmed_manually():
    game = ChessGame()
    arm = MockArm(game.board)
    controller = GameController(
        game, FakeVision(arm), ScriptedEngine("a1h8"), arm,
        robot_color=chess.WHITE, allow_manual_reply=True,
    )
    assert controller.step() is GameState.ERROR
    assert not arm.log and controller.pending_move is None


@pytest.mark.parametrize("problem", [None, "occupancy", "changes"])
def test_robot_move_awaits_reliable_verification_without_reexecution(problem):
    game = ChessGame()
    arm = MockArm(game.board)
    vision = FakeVision(arm)

    class UnsettledArm(MockArm):
        def execute(self, action):
            vision.confidence = 0.5
            return super().execute(action)

    arm = UnsettledArm(game.board)
    vision.arm = arm
    controller = GameController(
        game, vision, ScriptedEngine("e2e4"), arm, robot_color=chess.WHITE
    )
    assert controller.step() is GameState.VERIFY_ROBOT
    assert not game.history
    vision.confidence = 1.0
    if problem == "occupancy":
        vision.hidden_square = chess.E4
    elif problem == "changes":
        vision.report_changes = False
    expected = GameState.ERROR if problem else GameState.WAIT_HUMAN
    assert controller.step() is expected
    assert len(game.history) == (0 if problem else 1)
    assert len(vision.confirmed) == (1 if problem else 2)
    assert len(arm.log) == 1


def test_robot_observation_timeout_retries_only_verification():
    game = ChessGame()
    arm = MockArm(game.board)
    vision = FakeVision(arm)
    engine = ScriptedEngine("e2e4")

    class ObscuredAfterMotion(MockArm):
        def execute(self, action):
            result = super().execute(action)
            vision.stable = False
            return result

    arm = ObscuredAfterMotion(game.board)
    vision.arm = arm
    controller = GameController(game, vision, engine, arm, robot_color=chess.WHITE)
    assert controller.step() is GameState.VERIFY_ROBOT
    assert controller.step() is GameState.VERIFY_ROBOT
    assert controller.last_observation_timeout
    assert not game.history
    assert len(vision.confirmed) == 1
    vision.stable = True
    assert controller.step() is GameState.WAIT_HUMAN
    assert [move.uci() for move in game.history] == ["e2e4"]
    assert len(arm.log) == len(engine.positions) == 1


@pytest.mark.parametrize("robot_color", [chess.WHITE, chess.BLACK])
def test_failed_reference_confirmation_does_not_commit_move(robot_color):
    class FailingConfirmation(FakeVision):
        def confirm_observation(self, observation):
            if self.confirmed:
                raise TimeoutError("Reference could not be saved")
            super().confirm_observation(observation)

    game = ChessGame()
    arm = MockArm(game.board)
    vision = FailingConfirmation(arm)
    engine = ScriptedEngine("e2e4")
    controller = GameController(game, vision, engine, arm, robot_color=robot_color)
    if robot_color == chess.BLACK:
        assert controller.step() is GameState.WAIT_HUMAN
        arm.pieces[chess.E4] = arm.pieces.pop(chess.E2)
    assert controller.step() is GameState.ERROR
    assert "Reference could not be saved" in controller.error
    assert controller.last_observation_timeout is None
    assert game.board.fen() == chess.STARTING_FEN
    assert not game.history
    assert vision.reference == game.board.piece_map()
    assert controller.step() is GameState.ERROR
    assert len(arm.log) == (1 if robot_color == chess.WHITE else 0)


def test_final_recorded_human_move_can_be_confirmed_without_robot_reply():
    game = ChessGame()
    arm = MockArm(game.board)
    engine = ScriptedEngine()
    vision = FakeVision(arm)
    accepted = []

    def detect(board, before, after):
        assert before is vision.confirmed[0]
        assert after is vision._observation
        assert after.changed_squares == {"e2", "e4"}
        assert board.fen() == chess.STARTING_FEN
        accepted.append(after)
        return MoveDetection(DetectionStatus.FOUND, chess.Move.from_uci("e2e4"))

    controller = GameController(game, vision, engine, arm, human_move_detector=detect)
    assert controller.step() is GameState.WAIT_HUMAN
    arm.pieces[chess.E4] = arm.pieces.pop(chess.E2)
    vision.confidence = 0.5
    assert controller.step(execute_robot=False) is GameState.THINKING
    assert [move.uci() for move in game.history] == ["e2e4"]
    assert vision.confirmed[1:] == accepted
    assert not engine.positions
    assert not arm.log


def test_automatic_polling_waits_for_physical_start_and_reply():
    game = ChessGame()
    arm = MockArm(game.board)
    engine = ScriptedEngine("e7e5")
    physical = MockArm(game.board)
    vision = FakeVision(physical)
    controller = GameController(game, vision, engine, arm, wait_for_expected_position=True)

    piece = physical.pieces.pop(chess.E2)
    assert controller.step() is GameState.WAIT_HUMAN
    assert not controller.has_reference
    assert not vision.confirmed
    physical.pieces[chess.E2] = piece
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.last_detection.status is DetectionStatus.NO_MOVE
    assert not game.history

    physical.pieces[chess.E4] = physical.pieces.pop(chess.E2)
    arm.pieces = dict(physical.pieces)
    assert controller.step() is GameState.VERIFY_ROBOT
    assert controller.step() is GameState.VERIFY_ROBOT
    assert [move.uci() for move in game.history] == ["e2e4"]
    assert len(arm.log) == len(engine.positions) == 1
    assert len(vision.confirmed) == 2

    physical.pieces[chess.E6] = physical.pieces.pop(chess.E7)
    assert controller.step() is GameState.VERIFY_ROBOT
    physical.pieces[chess.E5] = physical.pieces.pop(chess.E6)
    vision.report_changes = False
    assert controller.step() is GameState.VERIFY_ROBOT
    assert len(vision.confirmed) == 2

    vision.report_changes = True
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.step() is GameState.WAIT_HUMAN
    assert controller.last_detection.status is DetectionStatus.NO_MOVE
    assert [move.uci() for move in game.history] == ["e2e4", "e7e5"]
    assert len(arm.log) == len(engine.positions) == 1
    assert len(vision.confirmed) == 3


def test_approval_is_explicit_checks_fresh_board_and_does_not_repeat_motion():
    game = ChessGame()
    arm = MockArm(game.board)
    engine = ScriptedEngine("e2e4")
    vision = FakeVision(arm)
    controller = GameController(game, vision, engine, arm, robot_color=chess.WHITE, require_approval=True,
                                auto_verify_robot=False)
    assert controller.step(approve_robot=True) is GameState.AWAIT_APPROVAL
    assert controller.proposal.move.uci() == "e2e4"
    assert not arm.log and not game.history
    assert controller.step() is GameState.AWAIT_APPROVAL
    vision.hidden_square = chess.A2
    assert controller.step(approve_robot=True) is GameState.AWAIT_APPROVAL
    assert "a2" in controller.feedback
    assert not arm.log
    vision.hidden_square = None
    vision.confidence = 0.3
    assert controller.step(approve_robot=True) is GameState.AWAIT_APPROVAL
    assert "уверенность" in controller.feedback
    vision.confidence = 1.0
    assert controller.step(approve_robot=True) is GameState.VERIFY_ROBOT
    assert controller.proposal is None
    assert len(arm.log) == 1 and not game.history
    assert controller.step(approve_robot=True) is GameState.WAIT_HUMAN
    assert len(arm.log) == len(game.history) == len(engine.positions) == 1
