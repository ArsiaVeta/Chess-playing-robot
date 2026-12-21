import cv2
import numpy as np
import pytest

from src.vision.board_transform import split_cells
from src.vision.cell_comparison import CellComparator


@pytest.mark.parametrize("size", [32, 320, 333, 800])
@pytest.mark.parametrize("lighting", [False, True])
def test_vector_scores_match_individual_cell_statistics(size, lighting):
    empty, board = np.random.default_rng(42).integers(0, 256, (2, size, size, 3), dtype=np.uint8)
    offset = (0.2, -0.1)
    scores = CellComparator(empty, offset, compensate_lighting=lighting).compare(board)

    def prepare(image):
        if lighting:
            small = cv2.resize(image, (320, 320), interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        return cv2.GaussianBlur(image, (5, 5), 0)

    now, ref = prepare(board), prepare(empty)
    delta = (now - ref) if lighting else cv2.absdiff(now, ref).mean(axis=2)
    for square, cell in split_cells(delta, margin=0).items():
        height, width = cell.shape[:2]
        y, x = np.ogrid[:height, :width]
        x, y = (x + 0.5) / width - 0.5, (y + 0.5) / height - 0.5
        mask = (x - offset[0])**2 + (y - offset[1])**2 <= (0.32 if lighting else 0.3)**2
        if lighting:
            d = np.maximum(abs(x), abs(y))
            background = np.median(cell[(d >= 0.2) & (d <= 0.37)], axis=0)
            expected = np.percentile(abs(cell[mask] - 0.75 * background).mean(axis=1), 75)
        else:
            expected = np.median(cell[mask])
        assert scores[square] == pytest.approx(expected, abs=1e-5)
