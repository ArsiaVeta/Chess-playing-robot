import cv2
import numpy as np

from src.vision.changes import detect_changes
from src.vision.occupancy import OccupancyDetector
from src.vision.stability import StabilityCheck


def make_board():
    rows, cols = np.ogrid[:320, :320]
    levels = np.where((rows // 40 + cols // 40) % 2, 60, 170).astype(np.uint8)
    return np.repeat(levels[:, :, None], 3, axis=2)


def test_lighting_compensation_keeps_real_piece_while_empty_squares_stay_empty():
    empty = make_board()
    darker = (empty - 24).copy()
    with_piece = darker.copy()
    cv2.circle(with_piece, (180, 180), 10, (240, 240, 240), -1)
    occupancy = OccupancyDetector(empty, threshold=9.5, compensate_lighting=True)

    assert not any(occupancy.analyze(darker).occupied.values())
    assert {square for square, value in occupancy.analyze(with_piece).occupied.items() if value} == {"e4"}
    assert detect_changes(darker, with_piece, occupancy).changed_squares == {"e4"}


def test_exposure_change_can_settle_but_large_stationary_cover_cannot():
    empty = make_board()
    darker = (0.8 * empty + 7).astype(np.uint8)
    gate = StabilityCheck(
        empty, stable_frames=3, motion_threshold=4, obstruction_area=2.75, compensate_lighting=True,
    )

    assert [gate.accept(frame) for frame in (empty, darker, darker)] == [False, False, True]
    occluded = darker.copy()
    cv2.rectangle(occluded, (0, 65), (140, 180), (25, 30, 200), -1)
    assert not any(gate.accept(occluded) for _ in range(5))


def test_bright_frame_keeps_a_real_piece_and_ignores_board_glare():
    empty = make_board()
    current = (empty.astype(np.int16) + 10).clip(0, 255).astype(np.uint8)
    current[120:160, 80:120] = np.clip(
        current[120:160, 80:120].astype(np.int16) + 5, 0, 255
    ).astype(np.uint8)
    cv2.circle(current, (180, 180), 12, (240, 240, 240), -1)
    occupancy = OccupancyDetector(empty, threshold=9.5, compensate_lighting=True, enhance_dark_contrast=True)

    result = occupancy.analyze(current)
    assert {square for square, occupied in result.occupied.items() if occupied} == {"e4"}
