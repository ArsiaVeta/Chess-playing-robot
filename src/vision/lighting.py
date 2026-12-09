import cv2
import numpy as np

from src.vision.board_transform import split_cells


class BoardLighting:
    def __init__(self, reference: np.ndarray) -> None:
        cell_size = reference.shape[0] // 8
        y, x = np.ogrid[:reference.shape[0], :reference.shape[1]]
        margin = cell_size // 5
        inner = (
            (x % cell_size >= margin) & (x % cell_size < cell_size - margin)
            & (y % cell_size >= margin) & (y % cell_size < cell_size - margin)
        )
        dark = (x // cell_size + y // cell_size) % 2 == 1
        self._inner = inner
        self._dark = inner & dark
        self._light = inner & ~dark
        self._reference = reference.astype(np.float32)
        self._dark_level = np.median(self._reference[self._dark], axis=0)
        self._contrast = np.median(self._reference[self._light], axis=0) - self._dark_level

    def normalize(self, image: np.ndarray) -> np.ndarray:
        normalized, _ = self.normalize_with_brightening(image)
        return normalized

    def normalize_with_brightening(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        image = image.astype(np.float32)
        delta = image - self._reference
        dark_shift = np.median(delta[self._dark], axis=0)
        light_shift = np.median(delta[self._light], axis=0)
        distinct_tones = self._contrast >= 15
        gain = np.clip(1 + (light_shift - dark_shift) / np.maximum(self._contrast, 1), 0.6, 1.4)
        bias = np.where(
            distinct_tones, dark_shift - self._dark_level * (gain - 1), np.median(delta[self._inner], axis=0)
        )
        gain = np.where(distinct_tones, gain, 1)
        normalized = np.clip(np.rint((image - bias) / gain), 0, 255).astype(np.uint8)
        return normalized, float(np.median(dark_shift))


class OccupancyLighting:
    def __init__(self, empty_board: np.ndarray, offset: tuple[float, float]) -> None:
        self._empty = _sample_for_occupancy(empty_board)
        self._lighting = BoardLighting(self._empty)
        y, x = np.ogrid[:40, :40]
        dx = (x + 0.5) / 40 - 0.5 - offset[0]
        dy = (y + 0.5) / 40 - 0.5 - offset[1]
        self._piece_region = dx**2 + dy**2 <= 0.32**2

    def evidence(self, board: np.ndarray) -> tuple[float, dict[str, float]]:
        corrected, brightening = self._lighting.normalize_with_brightening(_sample_for_occupancy(board))
        weight = float(np.clip((brightening - 2) / 4, 0, 1))
        if not weight:
            return 0.0, {}
        difference = cv2.absdiff(corrected, self._empty).mean(axis=2)
        scores = {
            square: float(np.median(cell[self._piece_region]))
            for square, cell in split_cells(difference, margin=0).items()
        }
        return weight, scores


def _sample_for_occupancy(board: np.ndarray) -> np.ndarray:
    small = cv2.resize(board, (320, 320), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0)
