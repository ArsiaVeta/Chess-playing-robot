"""Screen and camera chess sessions used by the desktop workbench."""

from pathlib import Path
from threading import Event

import chess

from src.chess_core.engine import StockfishEngine
from src.chess_core.game import ChessGame
from src.chess_core.move_detector import DetectionStatus, MoveDetection, detect_move
from src.controller.game_controller import GameController, GameState
from src.robot.arm import MovePiece, PlaceReservePiece, RemovePiece
from src.robot.mock_arm import MockArm
from src.vision.board_vision import BoardVision
from src.vision.live_frames import LiveCameraFrames


class TrainingEngine:
    """A small offline opponent for trying the application without Stockfish."""

    def choose_move(self, board):
        def score(move):
            board.push(move)
            try:
                if board.is_checkmate():
                    return 100, False, move.uci()
                return (sum(value * (len(board.pieces(piece, not board.turn)) -
                                    len(board.pieces(piece, board.turn)))
                            for piece, value in enumerate((1, 3, 3, 5, 9), start=1)),
                        move.to_square in (chess.D4, chess.E4, chess.D5, chess.E5), move.uci())
            finally:
                board.pop()

        # A mate outranks any finite material score.
        return max(board.legal_moves, key=score)

    def close(self):
        pass


class WorkbenchGame:
    def __init__(self, settings, camera, arm=None, *, confirm_moves=False):
        self.settings = settings
        self.game = ChessGame(settings.fen)
        if not self.game.board.is_valid():
            raise ValueError("Некорректная шахматная позиция")
        self.engine = StockfishEngine(settings.engine) if settings.use_stockfish else TrainingEngine()
        self.controller = None
        self.vision = None
        self.source = None
        self.cancelled = Event()
        self.explicit_move = None
        self.instructions = []
        if settings.mode == "screen":
            return

        physical = settings.mode == "robot"
        if physical and (arm is None or not arm.ready or arm.faulted):
            raise ValueError("Для игры рукой подключите Arduino и подтвердите исходную позу")
        if not camera.corners or not camera.empty_photo:
            raise ValueError("Сохраните углы и кадр пустой доски на вкладке «Камера»")
        if camera.calibrated_index is not None and camera.calibrated_index != camera.index:
            raise ValueError("Выбран другой источник камеры. Откройте или сохраните калибровку для него.")

        if physical:
            slots = tuple(arm.config.slots)
            reserve = arm.config.reserve_pieces()
            arm.reserve = reserve.copy()
            arm.captured.clear()
        else:
            slots = tuple(f"capture-{i}" for i in range(1, 33))
            reserve = {f"reserve-{piece.symbol()}": piece for piece in (
                chess.Piece(kind, color) for color in chess.COLORS
                for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
            )}
            arm = MockArm(self.game.board, reserve=reserve)

        self.source = LiveCameraFrames(camera.index)
        try:
            options = camera.options.copy()
            if options.pop("fit_start", False):
                options["calibrate_occupancy_from"] = frozenset(
                    chess.square_name(square) for square in self.game.board.piece_map()
                )
            self.vision = BoardVision.from_files(
                self.source, Path(camera.corners), Path(camera.empty_photo), **options,
            )
            self.controller = GameController(
                self.game, self.vision, self.engine, arm, robot_color=settings.robot_color,
                capture_slots=slots, reserve=reserve, min_confidence=camera.min_confidence,
                observation_timeout=camera.timeout, wait_for_expected_position=True,
                wait_for_robot_position=not physical, auto_verify_robot=physical,
                require_approval=physical and confirm_moves,
                before_robot_move=lambda plan: self._prepare(arm, plan, physical),
                human_move_detector=lambda board, before, after: self._detect(
                    board, before, after, camera.min_confidence,
                ),
            )
        except BaseException:
            self.source.close()
            raise

    def _prepare(self, arm, plan, physical):
        if self.cancelled.is_set():
            raise RuntimeError("Партия остановлена")
        if physical:
            arm.sync_position(self.game.board)
            arm.validate_actions(plan.actions)
        else:
            arm.pieces = self.game.board.piece_map()
        self.instructions = [f"Ответ: {self.game.board.san(plan.move)} ({plan.move.uci()})"]
        if not physical:
            for action in plan.actions:
                if isinstance(action, MovePiece):
                    self.instructions.append(f"{chess.square_name(action.source)} → {chess.square_name(action.target)}")
                elif isinstance(action, PlaceReservePiece):
                    self.instructions.append(f"Поставьте {action.piece.symbol()} на {chess.square_name(action.target)}")
                else:
                    self.instructions.append(f"Снимите фигуру с {chess.square_name(action.square)}")

    def _detect(self, board, before, after, min_confidence):
        detection = detect_move(board, before, after, min_confidence, require_changes=True)
        if self.explicit_move is None:
            return detection
        if self.explicit_move in detection.candidates:
            return MoveDetection(DetectionStatus.FOUND, self.explicit_move, detection.candidates,
                                 "Выбранный ход совпадает со свежим кадром.")
        return MoveDetection(DetectionStatus.INVALID, candidates=detection.candidates,
                             reason="Выбранный ход не совпадает со свежим кадром.")

    def advance(self, move=None, *, approve_robot=False):
        if self.cancelled.is_set():
            raise RuntimeError("Партия остановлена")
        if self.controller is not None:
            self.explicit_move = chess.Move.from_uci(move) if move else None
            try:
                state = self.controller.step(approve_robot=approve_robot)
                if state == GameState.AWAIT_APPROVAL:
                    plan = self.controller.proposal
                    self.instructions = [f"Предложен ответ {self.game.board.san(plan.move)} ({plan.move.uci()}).",
                                         "Уберите руки и подтвердите движение по USB. Камера сверит расстановку ещё раз."]
                    for action in plan.actions:
                        if isinstance(action, RemovePiece):
                            self.instructions.append(f"Снятие в слот «{action.slot}». Проверьте, что он свободен.")
                        elif isinstance(action, PlaceReservePiece):
                            self.instructions.append(f"Резервная фигура {action.piece.symbol()} в слоте «{action.slot}».")
                return state
            finally:
                self.explicit_move = None
        if move is not None:
            if self.game.turn == self.settings.robot_color:
                raise ValueError("Сейчас очередь соперника")
            self.game.push(move)
        if self.game.outcome is None and self.game.turn == self.settings.robot_color:
            reply = self.engine.choose_move(self.game.board)
            if not self.cancelled.is_set():
                self.game.push(reply)
        return GameState.FINISHED if self.game.outcome else GameState.WAIT_HUMAN

    def close(self):
        self.request_stop()
        try:
            if self.vision is not None:
                self.vision.close()
        finally:
            self.engine.close()

    def request_stop(self):
        self.cancelled.set()
        if self.source is not None:
            self.source.request_stop()
