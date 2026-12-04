import cv2
import numpy as np

from src.vision.occupancy import OccupancyDetector


def test_dark_piece_is_visible_without_treating_global_dimming_as_a_piece():
    y, x = np.ogrid[:320, :320]
    levels = np.where((y // 40 + x // 40) % 2, 95, 190).astype(np.uint8)
    empty = np.repeat(levels[:, :, None], 3, axis=2)
    dimmed = empty - 12
    with_piece = dimmed.copy()
    cv2.circle(with_piece, (20, 60), 14, (73, 73, 73), -1)

    regular = OccupancyDetector(empty, threshold=9.5, compensate_lighting=True)
    contrast = OccupancyDetector(
        empty, threshold=9.5, compensate_lighting=True, enhance_dark_contrast=True
    )

    assert not regular.analyze(with_piece).occupied["a7"]
    assert not any(contrast.analyze(dimmed).occupied.values())
    result = contrast.analyze(with_piece)
    assert {square for square, occupied in result.occupied.items() if occupied} == {"a7"}
