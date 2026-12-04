import cv2
import numpy as np

from src.common.squares import ALL_SQUARES, square_to_image_rc
from src.vision.board_transform import split_cells


_CELL_SIZE = 40
_SAMPLE_SIZE = _CELL_SIZE * 8


class DarkContrast:
    def __init__(self, empty_board: np.ndarray, offset: tuple[float, float]) -> None:
        self._empty = _sample_cells(empty_board)
        self._dark = np.array([sum(square_to_image_rc(square)) % 2 == 1 for square in ALL_SQUARES])
        y, x = np.ogrid[:_CELL_SIZE, :_CELL_SIZE]
        x = (x + 0.5) / _CELL_SIZE - 0.5
        y = (y + 0.5) / _CELL_SIZE - 0.5
        self._inner = np.maximum(abs(x), abs(y)) < 0.32
        self._piece = (x - offset[0])**2 + (y - offset[1])**2 <= 0.32**2

    def scores(self, board: np.ndarray) -> dict[str, float]:
        delta = (_sample_cells(board) - self._empty)[self._dark]
        background = np.percentile(delta[:, self._inner], 80, axis=1)
        shared_shift = np.percentile(background, 60)
        piece_shift = np.percentile(delta[:, self._piece], 80, axis=1)
        darkening = 1.5 * np.maximum(0, 1.2 * shared_shift - piece_shift)
        return {
            square: float(score)
            for square, score in zip(np.array(ALL_SQUARES)[self._dark], darkening)
        }


def _sample_cells(board: np.ndarray) -> np.ndarray:
    small = cv2.resize(board, (_SAMPLE_SIZE, _SAMPLE_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0)
    return np.array([cell for cell in split_cells(smoothed, margin=0).values()])
