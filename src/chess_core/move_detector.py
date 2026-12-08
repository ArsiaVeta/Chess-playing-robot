"""Conservative move inference from two board observations."""

import math
from collections.abc import Mapping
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


def _changed_squares(original: dict[int, chess.Piece], after: chess.Board) -> set[str]:
    return {chess.square_name(s) for s in chess.SQUARES if original.get(s) != after.piece_at(s)}


def detect_move(board: chess.Board, before: BoardObservation, after: BoardObservation,
                min_confidence: float = 0.9, *, require_changes: bool = False) -> MoveDetection:
    """Set require_changes for vision with a confirmed reference frame."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    if not before.stable or not after.stable:
        return MoveDetection(DetectionStatus.UNSTABLE, reason="Observation is not stable")
    if any(v < min_confidence for obs in (before, after) for v in obs.confidence.values()):
        return MoveDetection(DetectionStatus.INVALID, reason="Observation confidence is too low")
    if dict(before.occupied) != _occupancy(board):
        return MoveDetection(DetectionStatus.INVALID, reason="Before observation does not match the position")

    candidates = []
    original = board.piece_map()
    for move in board.legal_moves:
        trial = board.copy(stack=False)
        trial.push(move)
        if _occupancy(trial) != dict(after.occupied):
            continue
        changed = _changed_squares(original, trial)
        if (require_changes or after.changed_squares) and not changed.issubset(after.changed_squares):
            continue
        candidates.append(move)
    candidates = tuple(candidates)
    if len(candidates) == 1:
        return MoveDetection(DetectionStatus.FOUND, candidates[0], candidates, "One legal move matches")
    if candidates:
        return MoveDetection(DetectionStatus.AMBIGUOUS, candidates=candidates, reason="Multiple legal moves match")
    if dict(before.occupied) == dict(after.occupied) and not after.changed_squares:
        return MoveDetection(DetectionStatus.NO_MOVE, reason="No changes observed")
    return MoveDetection(DetectionStatus.INVALID, reason="No legal move matches the observation")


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
        return MoveDetection(DetectionStatus.UNSTABLE, reason="Observation is not stable")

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
        return MoveDetection(DetectionStatus.NO_MOVE, reason="No supported changes from the confirmed position")

    original = board.piece_map()
    candidates = []
    for move in board.legal_moves:
        trial = board.copy(stack=False)
        trial.push(move)
        if observed_changes != _changed_squares(original, trial):
            continue
        if all(bool(trial.piece_at(chess.parse_square(s))) == after.occupied[s] for s in observed_changes):
            candidates.append(move)

    matches = tuple(candidates)
    if len(matches) == 1:
        return MoveDetection(DetectionStatus.FOUND, matches[0], matches, "One legal move explains the changes")
    if matches:
        return MoveDetection(DetectionStatus.AMBIGUOUS, candidates=matches, reason="Multiple legal moves match")
    return MoveDetection(DetectionStatus.INVALID, reason="No legal move explains all supported changes")
