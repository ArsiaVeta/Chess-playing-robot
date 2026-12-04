import math
from pathlib import Path
from time import monotonic
from weakref import ReferenceType, ref

import numpy as np

from src.common.models import BoardObservation
from src.vision.board_transform import check_corners, load_calibration, load_warped_board, warp_board
from src.vision.camera import FrameSource, VideoSource
from src.vision.changes import detect_changes
from src.vision.consensus import BoardConsensus
from src.vision.live_frames import LiveCameraFrames
from src.vision.occupancy import OccupancyDetector
from src.vision.stability import StabilityCheck


class BoardVision:
    def __init__(
        self,
        source: FrameSource | LiveCameraFrames,
        corners: np.ndarray,
        image_size: tuple[int, int],
        empty_board: np.ndarray,
        *,
        occupancy_threshold: float = 8.0,
        offset: tuple[float, float] = (0.0, 0.0),
        transition_threshold: float = 8.0,
        replacement_threshold: float = 20.0,
        stable_frames: int = 3,
        motion_threshold: float = 4.0,
        obstruction_area: float = 2.75,
        compensate_lighting: bool = False,
        enhance_dark_contrast: bool = False,
        consensus_seconds: float | None = None,
        consensus_agreement: float = 0.7,
    ) -> None:
        if not 0 < transition_threshold <= replacement_threshold < 255:
            raise ValueError("Проверь пороги сравнения кадров")
        self._source = source
        self._video_fps = source.frames_per_second if isinstance(source, VideoSource) else None
        if consensus_seconds is None:
            consensus_seconds = 0.5 if isinstance(source, LiveCameraFrames) or self._video_fps else 0.0
        if not math.isfinite(consensus_seconds) or consensus_seconds < 0:
            raise ValueError("Интервал согласия кадров должен быть конечным неотрицательным числом")
        self._consensus = BoardConsensus(consensus_seconds, consensus_agreement) if consensus_seconds else None
        self._corners = check_corners(corners)
        self._image_size = image_size
        self._occupancy = OccupancyDetector(
            empty_board, threshold=occupancy_threshold, offset=offset,
            compensate_lighting=compensate_lighting, enhance_dark_contrast=enhance_dark_contrast,
        )
        self._board_size = empty_board.shape[0]
        self._transition_threshold = transition_threshold
        self._replacement_threshold = replacement_threshold
        self._stability = StabilityCheck(
            empty_board, stable_frames=stable_frames, motion_threshold=motion_threshold,
            obstruction_area=obstruction_area, compensate_lighting=compensate_lighting,
        )
        self._reference: tuple[BoardObservation, np.ndarray] | None = None
        self._pending: dict[int, tuple[ReferenceType[BoardObservation], np.ndarray]] = {}
        self._closed = False

    @classmethod
    def from_files(cls, source: FrameSource | LiveCameraFrames, calibration: Path, empty_photo: Path,
                   **options):
        corners, image_size = load_calibration(calibration)
        empty_board = load_warped_board(empty_photo, corners, image_size)
        return cls(source, corners, image_size, empty_board, **options)

    def get_initial_observation(self, *, timeout: float) -> BoardObservation:
        if self._reference is not None:
            raise RuntimeError("Начальная позиция уже подтверждена")
        return self._observe(timeout=timeout)

    def get_observation(self, *, timeout: float) -> BoardObservation:
        if self._reference is None:
            raise RuntimeError("Сначала нужно подтвердить начальную позицию")
        return self._observe(timeout=timeout)

    def _observe(self, *, timeout: float) -> BoardObservation:
        if self._closed:
            raise RuntimeError("Источник наблюдений закрыт")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Тайм-аут должен быть положительным числом")

        started = monotonic()
        deadline = started + timeout
        self._stability.reset()
        if self._consensus is not None:
            self._consensus.reset()
        while monotonic() < deadline:
            if isinstance(self._source, LiveCameraFrames):
                frame = self._source.read_fresh(started, deadline=deadline)
            else:
                frame = self._source.read()
            if frame is None:
                raise TimeoutError("Кадры закончились до получения устойчивого наблюдения")
            sample_time = frame.frame_id / self._video_fps if self._video_fps else monotonic()
            if frame.image.shape[1::-1] != self._image_size:
                raise ValueError("Размер кадра не совпадает с размером при калибровке")

            board = warp_board(frame.image, self._corners, size=self._board_size)
            if not self._stability.accept(board):
                if self._consensus is not None:
                    self._consensus.reset()
                continue

            occupancy = self._occupancy.analyze(board)
            if self._consensus is not None and not self._consensus.accept(sample_time, occupancy.occupied):
                continue
            changed = frozenset()
            if self._reference is not None:
                changed = detect_changes(
                    self._reference[1], board, self._occupancy,
                    transition_threshold=self._transition_threshold,
                    replacement_threshold=self._replacement_threshold,
                ).changed_squares
            if monotonic() >= deadline:
                break

            observation = BoardObservation(
                occupied=occupancy.occupied, confidence=occupancy.confidence, stable=True,
                changed_squares=changed, frame_id=frame.frame_id, timestamp=frame.timestamp,
            )
            self._pending = {key: pair for key, pair in self._pending.items() if pair[0]() is not None}
            self._pending[observation.frame_id] = ref(observation), board
            return observation

        raise TimeoutError("Не удалось получить устойчивый кадр вовремя")

    def confirm_observation(self, observation: BoardObservation) -> None:
        if self._closed:
            raise RuntimeError("Источник наблюдений закрыт")
        candidate = self._pending.get(observation.frame_id)
        if candidate is None or candidate[0]() is not observation:
            raise ValueError("Наблюдение не было выдано этим источником или уже устарело")

        remaining = {key: pair for key, pair in self._pending.items() if key > observation.frame_id}
        self._reference = observation, candidate[1]
        self._pending = remaining

    def close(self) -> None:
        self._closed = True
        self._pending.clear()
        self._source.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
