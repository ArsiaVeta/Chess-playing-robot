import math

import cv2
import numpy as np

from src.common.squares import ALL_SQUARES
from src.vision.board_transform import split_cells


def _regions(image, mask):
    """Select the same region from all 64 equal cells, in a1 through h8 order."""
    cell = image.shape[0] // 8
    cells = image.reshape(8, cell, 8, cell, *image.shape[2:]).swapaxes(1, 2)[::-1]
    return cells[:, :, mask]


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
        self._regular = self._reference.shape[0] % 8 == 0
        self._masks = {}
        radius = 0.32 if compensate_lighting else 0.3
        for cell in split_cells(self._reference, margin=0).values():
            height, width = shape = cell.shape[:2]
            if shape in self._masks:
                continue
            y, x = np.ogrid[:height, :width]
            dx = (x + 0.5) / width - 0.5
            dy = (y + 0.5) / height - 0.5
            self._masks[shape] = (dx - offset[0])**2 + (dy - offset[1])**2 <= radius**2
            if compensate_lighting:
                distance = np.maximum(abs(dx), abs(dy))
                self._background = (distance >= 0.2) & (distance <= 0.37)
            if self._regular:
                self._mask = self._masks[shape]
                break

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
        if self._compensate_lighting:
            delta = prepared - self._reference
            background = np.median(_regions(delta, self._background), axis=2, keepdims=True)
            region = _regions(delta, self._mask) - 0.75 * background
            scores = np.percentile(abs(region).mean(axis=3), 75, axis=2)
        else:
            diff = cv2.absdiff(prepared, self._reference)
            # Only the selected pixels need conversion to floating point.
            totals = np.add(diff[:, :, 0], diff[:, :, 1], dtype=np.uint16)
            totals += diff[:, :, 2]
            if not self._regular:
                return {
                    square: float(np.median(cell[self._masks[cell.shape]] / 3.0))
                    for square, cell in split_cells(totals, margin=0).items()
                }
            scores = np.median(_regions(totals, self._mask) / 3.0, axis=2)
        return dict(zip(ALL_SQUARES, scores.ravel().tolist()))


def _check_board(board: np.ndarray) -> None:
    if (
        board.ndim != 3 or board.shape[2] != 3 or board.dtype != np.uint8
        or board.shape[0] != board.shape[1] or board.shape[0] < 32
    ):
        raise ValueError("Ожидается квадратное BGR-изображение uint8 размером от 32×32")
