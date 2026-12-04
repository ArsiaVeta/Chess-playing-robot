import math

import cv2
import numpy as np

from src.vision.board_transform import split_cells


class CellComparator:
    def __init__(self, reference: np.ndarray, offset: tuple[float, float]) -> None:
        _check_board(reference)
        if len(offset) != 2 or any(not math.isfinite(value) or abs(value) > 0.2 for value in offset):
            raise ValueError("Смещение X и Y должно быть в пределах от −0.2 до 0.2")

        self._reference = _blur(reference)
        self._masks = {}
        for square, cell in split_cells(reference, margin=0).items():
            height, width = cell.shape[:2]
            y, x = np.ogrid[:height, :width]
            dx = (x + 0.5) / width - 0.5 - offset[0]
            dy = (y + 0.5) / height - 0.5 - offset[1]
            self._masks[square] = dx**2 + dy**2 <= 0.3**2

    def compare(self, board: np.ndarray) -> dict[str, float]:
        _check_board(board)
        if board.shape != self._reference.shape:
            raise ValueError("Размер выпрямленного кадра не совпадает с размером эталона")

        difference = cv2.absdiff(_blur(board), self._reference).mean(axis=2)
        return {
            square: float(np.median(cell[self._masks[square]]))
            for square, cell in split_cells(difference, margin=0).items()
        }


def _check_board(board: np.ndarray) -> None:
    if (
        board.ndim != 3 or board.shape[2] != 3 or board.dtype != np.uint8
        or board.shape[0] != board.shape[1] or board.shape[0] < 32
    ):
        raise ValueError("Ожидается квадратное BGR-изображение uint8 размером от 32×32")


def _blur(board: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(board, (5, 5), 0)
