import cv2
import numpy as np

from src.common.squares import square_to_image_rc
from src.vision.changes import detect_changes
from src.vision.occupancy import OccupancyDetector


def with_pieces(board, pieces):
    result = board.copy()
    for square, gray in pieces.items():
        row, col = square_to_image_rc(square)
        cv2.circle(result, (col * 100 + 50, row * 100 + 50), 29, (gray,) * 3, -1)
    return result


def test_capture_marks_both_squares_including_still_occupied_target():
    empty = np.full((800, 800, 3), 140, dtype=np.uint8)
    before = with_pieces(empty, {"e4": 225, "d5": 35, "a1": 225})
    after = with_pieces(empty, {"d5": 225, "a1": 225})
    occupancy = OccupancyDetector(empty)

    assert occupancy.analyze(before).occupied["d5"] and occupancy.analyze(after).occupied["d5"]
    assert detect_changes(before, after, occupancy).changed_squares == {"e4", "d5"}
    assert not detect_changes(after, after, occupancy).changed_squares


def test_occupancy_flip_without_visual_support_is_not_a_change():
    empty = np.full((800, 800, 3), 140, dtype=np.uint8)
    occupancy = OccupancyDetector(empty)
    before = with_pieces(empty, {"e2": 225, "f4": 150})
    after = with_pieces(empty, {"e4": 225, "f4": 146})

    assert occupancy.analyze(before).occupied["f4"]
    assert not occupancy.analyze(after).occupied["f4"]
    assert detect_changes(before, after, occupancy).changed_squares == {"e2", "e4"}


def test_small_changes_to_occupied_squares_do_not_look_like_replacement():
    empty = np.full((800, 800, 3), 140, dtype=np.uint8)
    before = with_pieces(empty, {"d5": 225})
    after = with_pieces(empty, {"d5": 210})
    result = detect_changes(before, after, OccupancyDetector(empty))

    assert result.scores["d5"] >= 8
    assert not result.changed_squares
