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
    """Deterministic two-ply opponent. Check the opponent's best reply to every move."""

    _values = (100, 320, 330, 500, 900)
    _center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
    _mate = 100_000

    def _value(self, board, color):
        ours = board.occupied_co[color]
        theirs = board.occupied_co[not color]
        material = sum(
            weight * ((pieces & ours).bit_count() - (pieces & theirs).bit_count())
            for weight, pieces in zip(self._values, (board.pawns, board.knights, board.bishops,
                                                     board.rooks, board.queens))
        )
        center = (self._center & ours).bit_count() - (self._center & theirs).bit_count()
        return material + 12 * center

    def choose_move(self, board):
        if board.is_game_over():
            raise ValueError("Партия уже завершена")
        trial = board.copy()
        side = board.turn
        best, selected = -self._mate - 1, None
        # Captures first give a useful early cutoff and deterministic tie-breaking.
        for move in sorted(board.legal_moves, key=board.is_capture, reverse=True):
            trial.push(move)
            if trial.is_checkmate():
                return move
            if trial.is_game_over():
                score = 0
            else:
                # Prefer developing a minor piece to shuffling a rook on equal material.
                bonus = 3 * (board.piece_type_at(move.from_square) in (chess.KNIGHT, chess.BISHOP)
                             and chess.square_rank(move.from_square) in (0, 7))
                score = self._mate
                for reply in sorted(trial.legal_moves, key=trial.is_capture, reverse=True):
                    trial.push(reply)
                    if trial.is_checkmate():
                        value = -self._mate
                    elif trial.is_insufficient_material() or trial.is_stalemate():
                        value = 0
                    else:
                        value = self._value(trial, side) + bonus
                    trial.pop()
                    score = min(score, value)
                    if score <= best:
                        break
            trial.pop()
            if score > best:
                best, selected = score, move
        return selected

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

        physical = settings.uses_arm
        if physical and (arm is None or not arm.ready or arm.faulted):
            raise ValueError("Для игры рукой подключите Arduino и подтвердите исходную позу")
        if settings.uses_camera and (not camera.corners or not camera.empty_photo):
            raise ValueError("Сохраните углы и кадр пустой доски на вкладке «Камера»")
        if settings.uses_camera and camera.calibrated_index not in (None, camera.index):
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

        try:
            if settings.uses_camera:
                self.source = LiveCameraFrames(camera.index)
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
                wait_for_robot_position=True, auto_verify_robot=physical,
                require_approval=physical and confirm_moves,
                preflight=(lambda plan: self._check_plan(arm, plan)) if physical else None,
                allow_manual_reply=physical, manual_input=not settings.uses_camera,
                before_robot_move=lambda plan: self._prepare(arm, plan, physical),
                human_move_detector=lambda board, before, after: self._detect(
                    board, before, after, camera.min_confidence,
                ),
            )
        except BaseException:
            if self.source is not None:
                self.source.close()
            self.engine.close()
            raise

    def _check_plan(self, arm, plan):
        if self.cancelled.is_set():
            raise RuntimeError("Партия остановлена")
        arm.sync_position(self.game.board)
        arm.validate_actions(plan.actions)

    def _prepare(self, arm, plan, physical):
        if self.cancelled.is_set():
            raise RuntimeError("Партия остановлена")
        if physical:
            if self.controller.require_approval:
                self._check_plan(arm, plan)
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
        if not self.settings.uses_camera and move is not None:
            if self.game.turn == self.settings.robot_color:
                raise ValueError("Сейчас очередь соперника")
            try:
                parsed = self.game.board.parse_san(move)
                self.game.push(parsed)
            except ValueError as exc:
                raise ValueError("Недопустимый ход. Введите ход в формате e2e4 или e4, Nf3, O-O.") from exc
        if self.controller is not None:
            self.explicit_move = chess.Move.from_uci(move) if self.settings.uses_camera and move else None
            try:
                state = self.controller.step(approve_robot=approve_robot)
                if state == GameState.AWAIT_MANUAL:
                    move = self.controller.pending_move
                    self.instructions = [
                        "Движение заблокировано. " + self.controller.manual_reason,
                        f"Переставьте фигуры вручную по ходу {self.game.board.san(move)} ({move.uci()}).",
                        "Оставьте слоты и резерв руки без изменений.",
                        "Уберите руки и проверьте ответ по камере." if self.settings.uses_camera else
                        "После перестановки подтвердите ручной ответ.",
                    ]
                elif state == GameState.AWAIT_APPROVAL:
                    plan = self.controller.proposal
                    self.instructions = [f"Предложен ответ {self.game.board.san(plan.move)} ({plan.move.uci()}).",
                                         "Уберите руки и подтвердите движение по USB." +
                                         (" Камера сверит расстановку ещё раз." if self.settings.uses_camera else "")]
                    for action in plan.actions:
                        if isinstance(action, RemovePiece):
                            self.instructions.append(f"Снятие в слот «{action.slot}». Проверьте, что он свободен.")
                        elif isinstance(action, PlaceReservePiece):
                            self.instructions.append(f"Резервная фигура {action.piece.symbol()} в слоте «{action.slot}».")
                elif state in (GameState.WAIT_HUMAN, GameState.FINISHED):
                    self.instructions.clear()
                return state
            finally:
                self.explicit_move = None
        if self.game.outcome is None and self.game.turn == self.settings.robot_color:
            reply = self.engine.choose_move(self.game.board.copy())
            if not self.cancelled.is_set():
                self.game.push(reply)
        return GameState.FINISHED if self.game.outcome else GameState.WAIT_HUMAN

    @property
    def can_undo_turn(self):
        if self.controller is not None or self.game.declared or self.cancelled.is_set():
            return False
        # A first move played by the computer has no human move to roll back.
        needed = 1 if self.game.turn == self.settings.robot_color else 2
        return len(self.game.board.move_stack) >= needed

    def undo_turn(self):
        if not self.can_undo_turn:
            raise ValueError("Отменить ход можно только в партии на экране после своего хода")
        if self.game.turn != self.settings.robot_color:
            self.game.undo()
        self.game.undo()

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
