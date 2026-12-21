from src.common.squares import ALL_SQUARES
from src.vision.consensus import BoardConsensus


def board(*occupied):
    return {square: square in occupied for square in ALL_SQUARES}


def test_agreement_waits_for_span_and_rejects_an_outlier_frame():
    gate = BoardConsensus(0.5, agreement=0.7)
    assert not gate.accept(0, board("e2"))
    assert not gate.accept(0.125, board("e2"))
    assert not gate.accept(0.25, board("e2"))
    assert not gate.accept(0.375, board("e2"))
    assert not gate.accept(0.5, board("e2", "f4"))
    assert gate.accept(0.625, board("e2"))


def test_disagreement_and_reset_require_a_new_window():
    gate = BoardConsensus(0.5)
    assert not gate.accept(0, board("e2"))
    assert not gate.accept(0.25, board("e4"))
    assert not gate.accept(0.5, board("e2"))

    gate.reset()
    assert not gate.accept(1, board("e4"))
    assert not gate.accept(1.25, board("e4"))
    assert gate.accept(1.5, board("e4"))


def test_slow_camera_can_confirm_but_a_duplicate_cannot_vote_twice():
    gate = BoardConsensus(0.5)
    assert not gate.accept(0, board("e2"))
    assert not gate.accept(1, board("e2"))
    assert not gate.accept(1, board("e2"))
    assert gate.accept(2, board("e2"))
    assert not gate.accept(0.2, board("e2"))
