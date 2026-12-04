import numpy as np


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
        return np.clip(np.rint((image - bias) / gain), 0, 255).astype(np.uint8)
