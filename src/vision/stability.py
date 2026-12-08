import math

import cv2
import numpy as np

from src.vision.lighting import BoardLighting


_SAMPLE_SIZE = 160
_PIXELS_PER_CELL = _SAMPLE_SIZE // 8
_OPEN_KERNEL = np.ones((3, 3), dtype=np.uint8)


def _sample(board: np.ndarray) -> np.ndarray:
    small = cv2.resize(board, (_SAMPLE_SIZE, _SAMPLE_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), 0)


class StabilityCheck:
    def __init__(
        self,
        empty_board: np.ndarray,
        *,
        stable_frames: int,
        motion_threshold: float,
        obstruction_area: float,
        compensate_lighting: bool = False,
    ) -> None:
        if isinstance(stable_frames, bool) or not isinstance(stable_frames, int) or stable_frames < 2:
            raise ValueError("Для устойчивости нужно не меньше двух кадров")
        if not math.isfinite(motion_threshold) or motion_threshold <= 0:
            raise ValueError("Порог движения должен быть положительным числом")
        if not math.isfinite(obstruction_area) or not 0 < obstruction_area <= 64:
            raise ValueError("Площадь перекрытия должна быть больше 0 и не больше 64 клеток")

        self._empty = _sample(empty_board)
        self._lighting = BoardLighting(self._empty) if compensate_lighting else None
        self._stable_frames = stable_frames
        self._motion_threshold = motion_threshold
        self._obstruction_pixels = obstruction_area * _PIXELS_PER_CELL**2
        self.reset()

    def reset(self) -> None:
        self._anchor: np.ndarray | None = None
        self._count = 0

    def _has_obstruction(self, foreground: np.ndarray, labels: np.ndarray, components: np.ndarray) -> bool:
        large = components[:, cv2.CC_STAT_AREA] >= self._obstruction_pixels
        large[0] = False
        if not np.any(large):
            return False

        padded = np.pad(foreground, 1)
        radius = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
        solid_core = radius >= 0.48 * _PIXELS_PER_CELL
        return bool(np.any(large[labels] & solid_core))

    def accept(self, board: np.ndarray) -> bool:
        sample = _sample(board)
        if self._lighting is not None:
            sample = self._lighting.normalize(sample)
        foreground_difference = cv2.absdiff(sample, self._empty).mean(axis=2)
        foreground = np.uint8(foreground_difference >= 30)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, _OPEN_KERNEL)
        _, labels, components, _ = cv2.connectedComponentsWithStats(foreground)
        if self._has_obstruction(foreground, labels, components):
            self.reset()
            return False

        if self._anchor is not None:
            difference = cv2.absdiff(sample, self._anchor).mean(axis=2)
            cell_difference = cv2.resize(difference, (8, 8), interpolation=cv2.INTER_AREA)
            if np.max(cell_difference) <= self._motion_threshold:
                self._count += 1
                return self._count >= self._stable_frames

        self._anchor = sample
        self._count = 1
        return False
