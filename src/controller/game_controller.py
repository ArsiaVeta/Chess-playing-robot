"""Coordinate an observed human move and a verified robot reply."""

from collections.abc import Callable, Mapping, Sequence
from enum import Enum
import math
from typing import Protocol

import chess

from src.chess_core.game import ChessGame
from src.chess_core.move_detector import DetectionStatus, MoveDetection, detect_move
from src.common.models import BoardObservation
from src.robot.arm import Arm, PlaceReservePiece, RemovePiece
from src.robot.move_planner import MovePlan, plan_move


class GameState(Enum):
    WAIT_HUMAN = "WAIT_HUMAN"
    VERIFY_HUMAN = "VERIFY_HUMAN"
    THINKING = "THINKING"
    AWAIT_APPROVAL = "AWAIT_APPROVAL"
    AWAIT_MANUAL = "AWAIT_MANUAL"
    EXECUTE_ROBOT = "EXECUTE_ROBOT"
    VERIFY_ROBOT = "VERIFY_ROBOT"
    ERROR = "ERROR"
    FINISHED = "FINISHED"


class Vision(Protocol):
    def get_initial_observation(self, *, timeout: float) -> BoardObservation:
        """Wait for a stable initial frame without a reference, or raise TimeoutError."""

    def get_observation(self, *, timeout: float) -> BoardObservation:
        """Wait for a fresh stable frame and compare it to the confirmed reference.

        Use frames acquired after the call starts, with no hand obstructing the
        board. Raise TimeoutError if no suitable frame arrives in time.
        """

    def confirm_observation(self, observation: BoardObservation) -> None:
        """Use the exact frame as reference, leaving the previous one intact on failure."""


class MoveEngine(Protocol):
    def choose_move(self, board: chess.Board) -> chess.Move: ...


class GameController:
    def __init__(
        self,
        game: ChessGame,
        vision: Vision | None,
        engine: MoveEngine,
        arm: Arm,
        *,
        robot_color: chess.Color = chess.BLACK,
        capture_slots: Sequence[str] = (),
        reserve: Mapping[str, chess.Piece] | None = None,
        min_confidence: float = 0.9,
        observation_timeout: float = 10.0,
        wait_for_expected_position: bool = False,
        wait_for_robot_position: bool | None = None,
        before_robot_move: Callable[[MovePlan], None] | None = None,
        after_robot_move: Callable[[MovePlan], None] | None = None,
        human_move_detector: Callable[[chess.Board, BoardObservation, BoardObservation], MoveDetection] | None = None,
        auto_verify_robot: bool = True,
        require_approval: bool = False,
        preflight: Callable[[MovePlan], None] | None = None,
        allow_manual_reply: bool = False,
        manual_input: bool = False,
    ):
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1")
        if not math.isfinite(observation_timeout) or observation_timeout <= 0:
            raise ValueError("observation_timeout must be positive and finite")
        self.game = game
        if manual_input != (vision is None):
            raise ValueError("Проверьте режим ввода ходов и источник камеры")
        self.vision = vision
        self.manual_input = manual_input
        self.engine = engine
        self.arm = arm
        self.robot_color = robot_color
        self.min_confidence = min_confidence
        self.observation_timeout = observation_timeout
        self._wait_for_expected_position = wait_for_expected_position
        self._wait_for_robot_position = (
            wait_for_expected_position if wait_for_robot_position is None else wait_for_robot_position
        )
        self.before_robot_move = before_robot_move
        self.after_robot_move = after_robot_move
        self.auto_verify_robot = auto_verify_robot
        self.require_approval = require_approval
        self.preflight = preflight
        self.allow_manual_reply = allow_manual_reply
        self.manual_reason = ""
        self.problem_squares: set[str] = set()
        self.proposal: MovePlan | None = None
        self.feedback: str = ""
        self._human_move_detector = human_move_detector
        self.state = GameState.FINISHED if game.outcome else GameState.WAIT_HUMAN
        self.error: str | None = None
        self.last_observation_timeout: str | None = None
        self.last_detection: MoveDetection | None = None
        self._baseline: BoardObservation | None = None
        self._pending_move: chess.Move | None = None
        self._reserve = dict(reserve or {})
        self._capture_slots = [
            slot for slot in dict.fromkeys(capture_slots) if slot not in self._reserve
        ]

    @property
    def has_reference(self) -> bool:
        return self._baseline is not None

    @property
    def pending_move(self) -> chess.Move | None:
        return self._pending_move

    @property
    def free_slots(self) -> tuple[str, ...]:
        return tuple(self._capture_slots)

    def step(self, *, execute_robot: bool = True, approve_robot: bool = False) -> GameState:
        """Poll once. Disabling execution still allows verification of a pending reply."""
        if self.state in (GameState.ERROR, GameState.FINISHED):
            return self.state
        if self.game.outcome is not None and self._pending_move is None:
            self.state = GameState.FINISHED
            return self.state
        try:
            self._step(execute_robot=execute_robot, approve_robot=approve_robot)
        except Exception as exc:
            stage = self.state
            self.error = f"{stage.value}: {type(exc).__name__}: {exc}"
            self.state = GameState.ERROR
        return self.state

    def _step(self, *, execute_robot: bool, approve_robot: bool) -> None:
        if self._pending_move is not None:
            if self.manual_input:
                if self.state is GameState.AWAIT_MANUAL and approve_robot:
                    self._commit_pending()
            else:
                self._verify_robot()
            return
        if self.proposal is not None:
            if execute_robot and approve_robot:
                if self.manual_input:
                    self._execute_robot(self.proposal)
                    return
                # The operator may have moved a piece while reading the proposal.
                # Check a fresh frame, retaining the original reference for verification.
                observation = self._read_observation()
                if observation is None or not self._reliable(observation):
                    return
                if not self._matches_position(self.game.board, observation, wait=True):
                    return
                if observation.changed_squares:
                    self.problem_squares.update(observation.changed_squares)
                    self.feedback = "До запуска изменились клетки " + ", ".join(sorted(observation.changed_squares))
                    return
                self._execute_robot(self.proposal)
            return
        if not self.manual_input and self._baseline is None:
            observation = self._read_observation(initial=True)
            if observation is None or not self._reliable(observation):
                return
            if not self._matches_position(
                self.game.board, observation, wait=self._wait_for_expected_position
            ):
                return
            self._confirm_observation(observation)
        elif not self.manual_input and self.game.turn != self.robot_color:
            self.state = GameState.VERIFY_HUMAN
            observation = self._read_observation()
            if observation is None:
                self.state = GameState.WAIT_HUMAN
                return
            if self._human_move_detector is None:
                detection = detect_move(
                    self.game.board, self._baseline, observation, self.min_confidence,
                    require_changes=True,
                )
            else:
                detection = self._human_move_detector(self.game.board, self._baseline, observation)
            self.last_detection = detection
            if detection.status is not DetectionStatus.FOUND or detection.move is None:
                self._reliable(observation)
                if detection.status == DetectionStatus.INVALID:
                    self.problem_squares.update(self._baseline.occupied_squares ^ observation.occupied_squares)
                    self.problem_squares.update(observation.changed_squares)
                self.state = GameState.WAIT_HUMAN
                return
            if detection.move not in self.game.board.legal_moves:
                raise ValueError("Detector returned an illegal move")
            self._confirm_observation(observation)
            self.game.push(detection.move)
        if self.game.outcome is not None:
            self.state = GameState.FINISHED
        elif self.game.turn == self.robot_color:
            if execute_robot:
                self.state = GameState.THINKING
                move = self.engine.choose_move(self.game.board.copy())
                if move not in self.game.board.legal_moves:
                    raise ValueError(f"Движок предложил недопустимый ход {move}")
                try:
                    plan = plan_move(self.game.board, move, capture_slots=self._capture_slots, reserve=self._reserve)
                    if self.preflight is not None:
                        self.preflight(plan)
                except ValueError as exc:
                    # This path exists only before the first physical command. After any
                    # attempted motion the result may be partial, so fail closed instead.
                    if not self.allow_manual_reply:
                        raise
                    self.manual_reason = str(exc)
                    self._pending_move = move
                    self.last_detection = None
                    self.state = GameState.AWAIT_MANUAL
                    return
                if self.require_approval:
                    self.proposal = plan
                    self.state = GameState.AWAIT_APPROVAL
                else:
                    self._execute_robot(plan)
            else:
                self.state = GameState.THINKING

    def _execute_robot(self, plan: MovePlan) -> None:
        self.proposal = None
        self.last_detection = None
        self.state = GameState.EXECUTE_ROBOT
        if self.before_robot_move is not None:
            self.before_robot_move(plan)
        for index, action in enumerate(plan.actions, start=1):
            result = self.arm.execute_step(action, final=index == len(plan.actions))
            if not result.success:
                raise RuntimeError(f"{result.status.value}: {result.message}")
            if isinstance(action, RemovePiece):
                self._capture_slots.remove(action.slot)
            elif isinstance(action, PlaceReservePiece):
                del self._reserve[action.slot]
        self._pending_move = plan.move
        self.state = GameState.VERIFY_ROBOT
        if self.after_robot_move is not None:
            self.after_robot_move(plan)
        if self.manual_input:
            self._commit_pending()
        elif self.auto_verify_robot:
            self._verify_robot()

    def _verify_robot(self) -> None:
        observation = self._read_observation()
        if observation is None or not self._reliable(observation):
            return
        move = self._pending_move
        assert move is not None
        expected = self.game.board.copy(stack=False)
        expected.push(move)
        wait = self._wait_for_robot_position or self.state is GameState.AWAIT_MANUAL
        if not self._matches_position(expected, observation, wait=wait):
            return
        changed = {
            chess.square_name(square) for square in chess.SQUARES
            if self.game.board.piece_at(square) != expected.piece_at(square)
        }
        if not changed.issubset(observation.changed_squares):
            self.problem_squares.update(changed - observation.changed_squares)
            self.feedback = "Камера пока не подтвердила изменения на " + ", ".join(
                sorted(changed - observation.changed_squares))
            if not wait:
                raise ValueError(self.feedback)
            return
        self._confirm_observation(observation)
        self._commit_pending()

    def _commit_pending(self) -> None:
        assert self._pending_move is not None
        self.game.push(self._pending_move)
        self._pending_move = None
        self.manual_reason = ""
        self.state = GameState.FINISHED if self.game.outcome else GameState.WAIT_HUMAN

    def _read_observation(self, *, initial: bool = False) -> BoardObservation | None:
        read = self.vision.get_initial_observation if initial else self.vision.get_observation
        self.last_observation_timeout = None
        self.feedback = ""
        self.problem_squares.clear()
        try:
            return read(timeout=self.observation_timeout)
        except TimeoutError as exc:
            self.last_observation_timeout = str(exc) or "Waiting for a stable frame timed out"
            return None

    def _confirm_observation(self, observation: BoardObservation) -> None:
        self.vision.confirm_observation(observation)
        self._baseline = observation

    def _reliable(self, observation: BoardObservation) -> bool:
        if not observation.stable:
            self.feedback = "Камера ждёт неподвижный кадр."
        else:
            weak = sorted(s for s, score in observation.confidence.items() if score < self.min_confidence)
            if weak:
                self.problem_squares.update(weak)
                self.feedback = "Низкая уверенность на клетках " + ", ".join(weak)
        return not self.feedback

    def _matches_position(self, board: chess.Board, observation: BoardObservation, *, wait: bool) -> bool:
        occupied = {chess.square_name(square) for square in board.piece_map()}
        actual = observation.occupied_squares
        if occupied == actual:
            return True
        self.problem_squares.update(occupied ^ actual)
        notes = []
        if occupied - actual:
            notes.append("Не видны фигуры на " + ", ".join(sorted(occupied - actual)))
        if actual - occupied:
            notes.append("Лишние фигуры на " + ", ".join(sorted(actual - occupied)))
        self.feedback = ". ".join(notes)
        if not wait:
            raise ValueError(f"Observed position does not match the expected position. {self.feedback}")
        return False
