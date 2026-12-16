import math
from collections import deque
from collections.abc import Mapping

import numpy as np

from src.common.squares import ALL_SQUARES


class BoardConsensus:
    def __init__(self, seconds: float, agreement: float = 0.7) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Интервал согласия кадров должен быть положительным")
        if not 0.5 < agreement <= 1:
            raise ValueError("Доля согласных кадров должна быть больше 0.5 и не больше 1")
        self._seconds = seconds
        self._agreement = agreement
        self._samples: deque[tuple[float, np.ndarray]] = deque()

    def reset(self) -> None:
        self._samples.clear()

    def accept(self, timestamp: float, occupied: Mapping[str, bool]) -> bool:
        if not math.isfinite(timestamp):
            raise ValueError("Время кадра должно быть конечным")
        if self._samples and timestamp <= self._samples[-1][0]:
            if timestamp == self._samples[-1][0]:
                return False
            self.reset()
        current = np.fromiter((occupied[square] for square in ALL_SQUARES), dtype=bool, count=64)
        self._samples.append((timestamp, current))
        cutoff = timestamp - self._seconds
        # Keep at least three distinct samples even when the frame period is
        # longer than the requested window (slow camera or expensive analysis).
        while len(self._samples) > 3 and self._samples[1][0] <= cutoff:
            self._samples.popleft()

        if len(self._samples) < 3 or self._samples[0][0] > cutoff + 1e-9:
            return False

        votes = np.count_nonzero([sample for _, sample in self._samples], axis=0)
        agreeing = np.where(current, votes, len(self._samples) - votes)
        return bool(np.all(agreeing >= math.ceil(self._agreement * len(self._samples))))
