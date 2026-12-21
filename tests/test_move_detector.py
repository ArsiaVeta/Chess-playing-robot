from dataclasses import replace

import chess
import pytest
from src.common.models import BoardObservation
from src.chess_core.move_detector import DetectionStatus, detect_move, detect_move_from_comparison


def observation(board, *, changed=(), stable=True, confidence=1.0):
    names = [chess.square_name(s) for s in chess.SQUARES]
    return BoardObservation({n: board.piece_at(chess.parse_square(n)) is not None for n in names},
                            {n: confidence for n in names}, stable, frozenset(changed))


def after_move(board, uci, **kwargs):
    after = board.copy()
    after.push_uci(uci)
    return observation(after, **kwargs)


def test_detect_normal_move_without_changing_board():
    board = chess.Board()
    result = detect_move(board, observation(board), after_move(board, "e2e4"))
    assert result.status is DetectionStatus.FOUND
    assert result.move.uci() == "e2e4"
    assert board.fen() == chess.STARTING_FEN


@pytest.mark.parametrize("fen,move", [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"),
])
def test_special_and_capture_moves(fen, move):
    board = chess.Board(fen)
    assert detect_move(board, observation(board), after_move(board, move)).move.uci() == move


def test_promotion_is_ambiguous():
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    result = detect_move(board, observation(board), after_move(board, "a7a8q"))
    assert result.status is DetectionStatus.AMBIGUOUS
    assert len(result.candidates) == 4


def test_rejects_inconsistent_or_unreliable_observation():
    board = chess.Board()
    other = board.copy()
    other.push_uci("e2e4")
    assert detect_move(board, observation(other), observation(other)).status is DetectionStatus.INVALID
    assert detect_move(board, observation(board), observation(board, stable=False)).status is DetectionStatus.UNSTABLE
    assert detect_move(board, observation(board), observation(board, confidence=0.2)).status is DetectionStatus.INVALID
    assert detect_move(board, observation(board), observation(board)).status is DetectionStatus.NO_MOVE
    invalid = board.copy()
    invalid.remove_piece_at(chess.E2)
    assert detect_move(board, observation(board), observation(invalid)).status is DetectionStatus.INVALID


def test_capture_ambiguity_can_be_resolved_with_changed_square():
    board = chess.Board("4k3/8/8/2p1p3/3R4/8/8/4K3 w - - 0 1")
    # A rook cannot capture diagonally; use a queen that can capture either pawn.
    board.set_piece_at(chess.D4, chess.Piece(chess.QUEEN, chess.WHITE))
    after = after_move(board, "d4c5")
    assert detect_move(board, observation(board), after).status is DetectionStatus.AMBIGUOUS
    after = after_move(board, "d4c5", changed={"d4", "c5"})
    assert detect_move(board, observation(board), after).move.uci() == "d4c5"


def comparison_scores(after, **scores):
    return dict.fromkeys(after.occupied, 0.0) | scores


def test_comparison_uses_visible_move_when_unrelated_cell_is_uncertain():
    board = chess.Board()
    after = after_move(board, "e2e4", confidence=0.7)
    after = replace(after, occupied=dict(after.occupied, a7=False))
    scores = comparison_scores(after, e2=24, e4=16, a7=5, a1=21)
    assert detect_move(board, observation(board), after).status is DetectionStatus.INVALID
    assert detect_move_from_comparison(board, after, scores).move.uci() == "e2e4"
    assert board.fen() == chess.STARTING_FEN


def test_comparison_requires_visible_replacement_on_capture():
    board = chess.Board("4k3/8/8/2p1p3/3Q4/8/8/4K3 w - - 0 1")
    after = after_move(board, "d4c5")
    scores = comparison_scores(after, d4=30)
    assert detect_move_from_comparison(board, after, scores).status is DetectionStatus.INVALID
    scores["c5"] = 65
    assert detect_move_from_comparison(board, after, scores).move.uci() == "d4c5"
    scores["e5"] = 35
    assert detect_move_from_comparison(board, after, scores).status is DetectionStatus.INVALID


def test_comparison_rejects_unexplained_change_and_unstable_observation():
    board = chess.Board()
    after = after_move(board, "e2e4")
    scores = comparison_scores(after, e2=24, e4=16, h5=42)
    assert detect_move_from_comparison(board, after, scores).status is DetectionStatus.INVALID
    after = replace(after, stable=False)
    assert detect_move_from_comparison(board, after, scores).status is DetectionStatus.UNSTABLE


def test_comparison_does_not_infer_move_from_weak_changes():
    board = chess.Board()
    after = observation(board)
    after = replace(after, occupied=dict(after.occupied, a7=False))
    scores = comparison_scores(after, a7=5, a1=21)
    assert detect_move_from_comparison(board, after, scores).status is DetectionStatus.NO_MOVE


def test_comparison_leaves_promotion_ambiguous():
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    after = after_move(board, "a7a8q")
    scores = comparison_scores(after, a7=28, a8=30)
    result = detect_move_from_comparison(board, after, scores)
    assert result.status is DetectionStatus.AMBIGUOUS
    assert len(result.candidates) == 4


@pytest.mark.parametrize("fen", [
    chess.STARTING_FEN,
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
])
def test_transition_masks_match_rules_for_every_legal_move(fen):
    from src.chess_core.move_detector import _legal_transitions
    board = chess.Board(fen)
    original = board.fen()
    transitions = list(_legal_transitions(board))
    assert len(transitions) == board.legal_moves.count()
    for move, occupied, changed in transitions:
        after = board.copy()
        after.push(move)
        assert occupied == after.occupied
        assert changed == sum(chess.BB_SQUARES[s] for s in chess.SQUARES if board.piece_at(s) != after.piece_at(s))
    assert board.fen() == original and not board.move_stack
