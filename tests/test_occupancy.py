import cv2
import numpy as np
import pytest

from src.common.squares import ALL_SQUARES, square_to_image_rc
from src.vision.occupancy import OccupancyDetector


def make_board():
    image = np.zeros((800, 800, 3), dtype=np.uint8)
    for square in ALL_SQUARES:
        row, col = square_to_image_rc(square)
        image[row * 100:(row + 1) * 100, col * 100:(col + 1) * 100] = 50 if (row + col) % 2 else 200
    return image


def add_piece(image, square, color):
    row, col = square_to_image_rc(square)
    cv2.circle(image, (col * 100 + 50, row * 100 + 50), 24, (color,) * 3, -1)


def occupied(result):
    return {square for square, value in result.occupied.items() if value}


def test_empty_board_and_both_piece_colors():
    empty = make_board()
    detector = OccupancyDetector(empty)
    assert occupied(detector.analyze(empty)) == set()

    board = empty.copy()
    add_piece(board, "e2", 240)
    add_piece(board, "e4", 20)
    result = detector.analyze(board)
    assert occupied(result) == {"e2", "e4"}
    assert set(result.confidence) == set(ALL_SQUARES)
    assert set(result.scores) == set(ALL_SQUARES)
    assert all(0 <= score <= 1 for score in result.confidence.values())


def test_pawn_move_and_small_projection_into_neighbor():
    empty = make_board()
    detector = OccupancyDetector(empty)
    before = empty.copy()
    after = empty.copy()
    add_piece(before, "e2", 240)
    add_piece(after, "e4", 240)
    row, col = square_to_image_rc("f4")
    cv2.rectangle(after, (col * 100 + 15, row * 100 + 33), (col * 100 + 38, row * 100 + 67),
                  (245, 245, 245), -1)

    assert occupied(detector.analyze(before)) == {"e2"}
    assert occupied(detector.analyze(after)) == {"e4"}


def test_confidence_falls_near_threshold():
    empty = make_board()
    detector = OccupancyDetector(empty)
    weak = empty.copy()
    strong = empty.copy()
    add_piece(weak, "e4", 191)
    add_piece(strong, "e4", 150)
    assert detector.analyze(weak).confidence["e4"] < detector.analyze(strong).confidence["e4"]


def test_rejects_mismatched_board():
    detector = OccupancyDetector(make_board())
    with pytest.raises(ValueError, match="Размер"):
        detector.analyze(np.zeros((400, 400, 3), dtype=np.uint8))
