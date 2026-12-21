import math
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from weakref import ReferenceType, ref

import numpy as np

from src.common.models import BoardObservation
from src.common.squares import ALL_SQUARES_SET
from src.vision.board_alignment import BoardAligner
from src.vision.board_transform import check_corners, load_calibration, load_warped_board, warp_board
from src.vision.camera import FrameSource, VideoSource
from src.vision.cell_comparison import CellComparator
from src.vision.changes import changed_from_scores
from src.vision.consensus import BoardConsensus
from src.vision.live_frames import LiveCameraFrames
from src.vision.occupancy import OccupancyDetector
from src.vision.stability import StabilityCheck


@dataclass(frozen=True)
class _ConfirmedBoard:
    observation: BoardObservation
    image: np.ndarray
    comparator: CellComparator


@dataclass(frozen=True)
class _PendingBoard:
    observation: ReferenceType[BoardObservation]
    image: np.ndarray
    scores: dict[str, float] | None
    reference_frame_id: int | None
    detector: OccupancyDetector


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
        keep_unchanged_below: float | None = None,
        align_frames: bool = False,
        calibrate_occupancy_from: frozenset[str] | None = None,
    ) -> None:
        if not 0 < transition_threshold <= replacement_threshold < 255:
            raise ValueError("Проверь пороги сравнения кадров")
        if keep_unchanged_below is not None and not 0.5 <= keep_unchanged_below <= 1:
            raise ValueError("Граница слабой уверенности должна быть от 0.5 до 1")
        self._keep_unchanged_below = keep_unchanged_below
        self._source = source
        self._video_fps = source.frames_per_second if isinstance(source, VideoSource) else None
        if consensus_seconds is None:
            consensus_seconds = 0.5 if isinstance(source, LiveCameraFrames) or self._video_fps else 0.0
        if not math.isfinite(consensus_seconds) or consensus_seconds < 0:
            raise ValueError("Интервал согласия кадров должен быть конечным неотрицательным числом")
        self._consensus = BoardConsensus(consensus_seconds, consensus_agreement) if consensus_seconds else None
        self._corners = check_corners(corners, image_size).copy()
        self._image_size = image_size
        self._occupancy = OccupancyDetector(
            empty_board, threshold=occupancy_threshold, offset=offset,
            compensate_lighting=compensate_lighting, enhance_dark_contrast=enhance_dark_contrast,
        )
        self._expected_start = None if calibrate_occupancy_from is None else frozenset(calibrate_occupancy_from)
        if self._expected_start is not None and not (self._expected_start and self._expected_start < ALL_SQUARES_SET):
            raise ValueError("Для подбора зоны нужны занятые и свободные клетки доски")
        self._empty_board = empty_board
        self._board_size = empty_board.shape[0]
        self._aligner = BoardAligner(empty_board) if align_frames else None
        self._transition_threshold = transition_threshold
        self._replacement_threshold = replacement_threshold
        self._stability = StabilityCheck(
            empty_board, stable_frames=stable_frames, motion_threshold=motion_threshold,
            obstruction_area=obstruction_area, compensate_lighting=compensate_lighting,
        )
        self._reference: _ConfirmedBoard | None = None
        self._pending: dict[int, _PendingBoard] = {}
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

        expected_start = self._expected_start if self._reference is None else None
        detector = self._occupancy if expected_start is None else None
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
            sample_time = frame.frame_id / self._video_fps if self._video_fps else frame.acquired_at
            if sample_time is None:
                sample_time = monotonic()
            if frame.image.shape[1::-1] != self._image_size:
                raise ValueError("Размер кадра не совпадает с размером при калибровке")

            board = warp_board(frame.image, self._corners, size=self._board_size)
            if self._aligner is not None:
                board = self._aligner.align(board)
            if not self._stability.accept(board):
                if self._consensus is not None:
                    self._consensus.reset()
                if expected_start is not None:
                    detector = None
                continue

            if detector is None:
                match = self._occupancy.fit_to_position(self._empty_board, board, expected_start)
                if match is None:
                    continue
                detector, occupancy = match
            else:
                occupancy = detector.analyze(board)
            occupied = occupancy.occupied
            if expected_start is not None and any(
                value != (square in expected_start) for square, value in occupied.items()
            ):
                detector = None
                if self._consensus is not None:
                    self._consensus.reset()
                continue
            confidence = occupancy.confidence
            scores = None
            if self._reference is not None and self._keep_unchanged_below is not None:
                scores = self._reference.comparator.compare(board)
                previous = self._reference.observation.occupied
                for square, value in occupied.items():
                    if (
                        value != previous[square]
                        and confidence[square] < self._keep_unchanged_below
                        and scores[square] < self._transition_threshold
                    ):
                        occupied[square] = previous[square]
                        confidence[square] = 0.5
            if self._consensus is not None and not self._consensus.accept(sample_time, occupied):
                continue
            changed = frozenset()
            if self._reference is not None:
                if scores is None:
                    scores = self._reference.comparator.compare(board)
                changed = changed_from_scores(
                    scores, self._reference.observation.occupied, occupied,
                    transition_threshold=self._transition_threshold,
                    replacement_threshold=self._replacement_threshold,
                )
            if monotonic() >= deadline:
                break

            observation = BoardObservation(
                occupied=occupied, confidence=confidence, stable=True,
                changed_squares=changed, frame_id=frame.frame_id, timestamp=frame.timestamp,
            )
            reference_id = self._reference.observation.frame_id if self._reference is not None else None
            self._pending = {
                key: pending for key, pending in self._pending.items() if pending.observation() is not None
            }
            self._pending[observation.frame_id] = _PendingBoard(
                ref(observation), board, scores, reference_id, detector
            )
            return observation

        raise TimeoutError("Не удалось получить устойчивый кадр вовремя")

    def comparison_scores(self, observation: BoardObservation) -> dict[str, float]:
        candidate = self._pending.get(observation.frame_id)
        if (
            candidate is None
            or candidate.observation() is not observation
            or candidate.scores is None
            or self._reference is None
            or candidate.reference_frame_id != self._reference.observation.frame_id
        ):
            raise ValueError("Для наблюдения нет сравнения с текущим подтверждённым кадром")
        return candidate.scores.copy()

    def confirm_observation(self, observation: BoardObservation) -> None:
        if self._closed:
            raise RuntimeError("Источник наблюдений закрыт")
        candidate = self._pending.get(observation.frame_id)
        if candidate is None or candidate.observation() is not observation:
            raise ValueError("Наблюдение не было выдано этим источником или уже устарело")

        image = candidate.image
        detector = candidate.detector
        comparator = CellComparator(image, detector.offset, compensate_lighting=detector.compensate_lighting)
        self._reference = _ConfirmedBoard(observation, image, comparator)
        self._occupancy = detector
        # Every candidate so far was measured against the old reference. Even
        # a later frame must be sampled afresh once a move has been committed.
        self._pending.clear()

    def close(self) -> None:
        self._closed = True
        self._pending.clear()
        self._source.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
