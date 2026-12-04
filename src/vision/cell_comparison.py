import math

import cv2
import numpy as np

from src.vision.board_transform import split_cells


class CellComparator:
    def __init__(
        self, reference: np.ndarray, offset: tuple[float, float], *, compensate_lighting: bool = False
    ) -> None:
        _check_board(reference)
        if len(offset) != 2 or any(not math.isfinite(value) or abs(value) > 0.2 for value in offset):
            raise ValueError("Смещение X и Y должно быть в пределах от −0.2 до 0.2")

        self._shape = reference.shape
        self._compensate_lighting = compensate_lighting
        self._reference = self._prepare(reference)
        self._masks = {}
        self._background_masks = {}
        radius = 0.32 if compensate_lighting else 0.3
        for square, cell in split_cells(self._reference, margin=0).items():
            height, width = cell.shape[:2]
            y, x = np.ogrid[:height, :width]
            dx = (x + 0.5) / width - 0.5
            dy = (y + 0.5) / height - 0.5
            self._masks[square] = (dx - offset[0])**2 + (dy - offset[1])**2 <= radius**2
            if compensate_lighting:
                distance = np.maximum(abs(dx), abs(dy))
                self._background_masks[square] = (distance >= 0.2) & (distance <= 0.37)

    def _prepare(self, board: np.ndarray) -> np.ndarray:
        if self._compensate_lighting:
            small = cv2.resize(board, (320, 320), interpolation=cv2.INTER_AREA)
            return cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        return cv2.GaussianBlur(board, (5, 5), 0)

    def compare(self, board: np.ndarray) -> dict[str, float]:
        _check_board(board)
        if board.shape != self._shape:
            raise ValueError("Размер выпрямленного кадра не совпадает с размером эталона")

        prepared = self._prepare(board)
        if not self._compensate_lighting:
            difference = cv2.absdiff(prepared, self._reference).mean(axis=2)
            return {
                square: float(np.median(cell[self._masks[square]]))
                for square, cell in split_cells(difference, margin=0).items()
            }

        scores = {}
        for square, delta in split_cells(prepared - self._reference, margin=0).items():
            background_shift = np.median(delta[self._background_masks[square]], axis=0)
            region = delta[self._masks[square]] - 0.75 * background_shift
            scores[square] = float(np.percentile(abs(region).mean(axis=1), 75))
        return scores


def _check_board(board: np.ndarray) -> None:
    if (
        board.ndim != 3 or board.shape[2] != 3 or board.dtype != np.uint8
        or board.shape[0] != board.shape[1] or board.shape[0] < 32
    ):
        raise ValueError("Ожидается квадратное BGR-изображение uint8 размером от 32×32")