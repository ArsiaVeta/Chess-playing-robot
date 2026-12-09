import cv2
import numpy as np

from src.vision.stability import StabilityCheck


def test_stability_distinguishes_a_narrow_row_from_a_stationary_cover():
    empty = np.full((320, 320, 3), 145, dtype=np.uint8)
    row = empty.copy()
    cv2.rectangle(row, (20, 66), (290, 88), (35, 40, 65), -1)
    cover = empty.copy()
    cv2.rectangle(cover, (0, 65), (140, 180), (35, 40, 65), -1)
    gate = StabilityCheck(empty, stable_frames=3, motion_threshold=4, obstruction_area=2.75)

    assert [gate.accept(row) for _ in range(3)] == [False, False, True]
    assert not any(gate.accept(cover) for _ in range(5))
    assert [gate.accept(row) for _ in range(3)] == [False, False, True]
