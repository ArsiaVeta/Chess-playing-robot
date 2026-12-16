"""Conservative move inference from two board observations."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum

import chess
from src.common.models import BoardObservation


class DetectionStatus(Enum):
    FOUND = "FOUND"
    NO_MOVE = "NO_MOVE"
    AMBIGUOUS = "AMBIGUOUS"
    INVALID = "INVALID"
    UNSTABLE = "UNSTABLE"


@dataclass(frozen=True)
class MoveDetection:
    status: DetectionStatus
    move: chess.Move | None = None
    candidates: tuple[chess.Move, ...] = ()
    reason: str = ""


def _occupancy(board: chess.Board) -> dict[str, bool]:
    return {chess.square_name(s): board.piece_at(s) is not None for s in chess.SQUARES}


def _observation_mask(observation: BoardObservation) -> int:
    return sum(chess.BB_SQUARES[s] for s, name in enumerate(chess.SQUARE_NAMES) if observation.occupied[name])


def _change_mask(changed: frozenset[str] | set[str]) -> int:
    return sum(chess.BB_SQUARES[chess.parse_square(name)] for name in changed)


def _legal_transitions(board: chess.Board) -> Iterator[tuple[chess.Move, int, int]]:
    """Yield the occupied and changed masks without copying 64 cells per candidate."""
    trial = None
    for move in board.legal_moves:
        if board.is_castling(move) or board.is_en_passant(move):
            # Let python-chess resolve special moves, including Chess960 rook
            # placements where a square can stay occupied but change identity.
            if trial is None:
                trial = board.copy(stack=False)
            trial.push(move)
            occupied = trial.occupied
            changed = ((board.occupied ^ occupied) | (board.kings ^ trial.kings) |
                       (board.rooks ^ trial.rooks))
            trial.pop()
        else:
            source = chess.BB_SQUARES[move.from_square]
            target = chess.BB_SQUARES[move.to_square]
            occupied = (board.occupied & ~source) | target
            changed = source | target
        yield move, occupied, changed


def detect_move(board: chess.Board, before: BoardObservation, after: BoardObservation,
                min_confidence: float = 0.9, *, require_changes: bool = False) -> MoveDetection:
    """Set require_changes for vision with a confirmed reference frame."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    if not before.stable or not after.stable:
        return MoveDetection(DetectionStatus.UNSTABLE, reason="Кадр нестабилен")
    if any(v < min_confidence for obs in (before, after) for v in obs.confidence.values()):
        return MoveDetection(DetectionStatus.INVALID, reason="Низкая уверенность распознавания")
    if _observation_mask(before) != board.occupied:
        return MoveDetection(DetectionStatus.INVALID, reason="Эталонный кадр не совпадает с текущей позицией")

    seen = _observation_mask(after)
    changes = _change_mask(after.changed_squares)
    if not board.chess960 and seen == board.occupied and not changes:
        return MoveDetection(DetectionStatus.NO_MOVE, reason="С момента последнего хода изменений нет")
    candidates = tuple(
        move for move, occupied, changed in _legal_transitions(board)
        if occupied == seen and (not (require_changes or changes) or changed & changes == changed)
    )
    if len(candidates) == 1:
        return MoveDetection(DetectionStatus.FOUND, candidates[0], candidates, "Ход распознан")
    if candidates:
        return MoveDetection(DetectionStatus.AMBIGUOUS, candidates=candidates, reason="Подходят несколько ходов")
    if board.occupied == seen and not changes:
        return MoveDetection(DetectionStatus.NO_MOVE, reason="Изменений нет")
    return MoveDetection(DetectionStatus.INVALID, reason="Расстановка не соответствует легальному ходу")


def detect_move_from_comparison(
    board: chess.Board,
    after: BoardObservation,
    scores: Mapping[str, float],
    *,
    transition_threshold: float = 10.0,
    replacement_threshold: float = 25.0,
) -> MoveDetection:
    if not 0 < transition_threshold <= replacement_threshold < 255:
        raise ValueError("Invalid comparison thresholds")
    if scores.keys() != after.occupied.keys() or any(
        not math.isfinite(score) or score < 0 for score in scores.values()
    ):
        raise ValueError("Expected finite nonnegative scores for all 64 squares")
    if not after.stable:
        return MoveDetection(DetectionStatus.UNSTABLE, reason="Кадр нестабилен")

    occupied_before = _occupancy(board)
    observed_changes = {
        square
        for square, score in scores.items()
        if score >= (
            transition_threshold
            if occupied_before[square] != after.occupied[square]
            else replacement_threshold
        )
    }
    if not observed_changes:
        return MoveDetection(DetectionStatus.NO_MOVE, reason="С момента последнего хода изменений нет")

    mask = _change_mask(observed_changes)
    seen = _observation_mask(after)
    matches = tuple(
        move for move, occupied, changed in _legal_transitions(board)
        if mask == changed and not ((occupied ^ seen) & mask)
    )
    if len(matches) == 1:
        return MoveDetection(DetectionStatus.FOUND, matches[0], matches, "Ход распознан")
    if matches:
        return MoveDetection(DetectionStatus.AMBIGUOUS, candidates=matches, reason="Подходят несколько ходов")
    return MoveDetection(DetectionStatus.INVALID, reason="Расстановка не соответствует легальному ходу")
