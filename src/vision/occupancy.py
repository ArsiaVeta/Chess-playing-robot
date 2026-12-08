import argparse
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from src.common.squares import ALL_SQUARES, square_to_image_rc
from src.vision.board_transform import CONFIG_PATH, draw_grid, load_calibration, load_warped_board
from src.vision.cell_comparison import CellComparator
from src.vision.dark_contrast import DarkContrast
from src.vision.lighting import OccupancyLighting


@dataclass(frozen=True)
class OccupancyResult:
    occupied: dict[str, bool]
    confidence: dict[str, float]
    scores: dict[str, float]


class OccupancyDetector:
    def __init__(
        self,
        empty_board: np.ndarray,
        *,
        threshold: float = 8.0,
        offset: tuple[float, float] = (0.0, 0.0),
        compensate_lighting: bool = False,
        enhance_dark_contrast: bool = False,
    ) -> None:
        if not 0 < threshold < 255:
            raise ValueError("Порог должен быть больше 0 и меньше 255")

        self.threshold = threshold
        self.offset = tuple(offset)
        self.compensate_lighting = compensate_lighting
        self._comparator = CellComparator(empty_board, self.offset, compensate_lighting=compensate_lighting)
        self._dark_contrast = DarkContrast(empty_board, self.offset) if enhance_dark_contrast else None
        self._lighting = OccupancyLighting(empty_board, self.offset) if compensate_lighting else None

    def fit_to_position(
        self, empty_board: np.ndarray, board: np.ndarray, expected: frozenset[str]
    ) -> tuple["OccupancyDetector", OccupancyResult] | None:
        if not expected or not expected < set(ALL_SQUARES):
            raise ValueError("Для подбора зоны нужны занятые и свободные клетки доски")
        axes = (0.0, -0.1, 0.1, -0.2, 0.2)
        offsets = dict.fromkeys((self.offset, *product(axes, repeat=2)))
        best_quality = 0.0
        best_match = None
        for offset in offsets:
            detector = self if offset == self.offset else OccupancyDetector(
                empty_board, threshold=self.threshold, offset=offset,
                compensate_lighting=self.compensate_lighting,
                enhance_dark_contrast=self._dark_contrast is not None,
            )
            result = detector.analyze(board)
            occupied = [score for square, score in result.scores.items() if square in expected]
            vacant = [score for square, score in result.scores.items() if square not in expected]
            margin = min(min(occupied) - self.threshold, self.threshold - max(vacant))
            if margin <= 0:
                continue
            separation = np.percentile(occupied, 25) - np.percentile(vacant, 75)
            quality = min(margin, 1.0) * separation
            if quality > best_quality:
                best_quality = quality
                best_match = detector, result
        return best_match

    def analyze(self, board: np.ndarray) -> OccupancyResult:
        scores = self._comparator.compare(board)
        dark = self._dark_contrast.scores(board) if self._dark_contrast is not None else {}
        weight, corrected = self._lighting.evidence(board) if self._lighting is not None else (0.0, {})
        for square, local in scores.items():
            dark_score = dark.get(square, 0.0)
            score = max(local, dark_score)
            if weight:
                confirmed = (max(local, 0.6 * dark_score) + 0.8 * corrected[square]) / 2
                score = (1 - weight) * score + weight * confirmed
            scores[square] = score
        occupied = {square: score >= self.threshold for square, score in scores.items()}
        confidence = {
            square: 0.5 + 0.5 * min(1.0, abs(score - self.threshold) / self.threshold)
            for square, score in scores.items()
        }
        return OccupancyResult(occupied, confidence, scores)


def draw_occupancy(board: np.ndarray, result: OccupancyResult) -> np.ndarray:
    canvas = draw_grid(board)
    cell = canvas.shape[0] / 8
    for square in ALL_SQUARES:
        row, col = square_to_image_rc(square)
        origin = (round((col + 0.08) * cell), round((row + 0.87) * cell))
        occupied = result.occupied[square]
        color = (80, 240, 100) if occupied else (240, 240, 240)
        state = "X" if occupied else "-"
        label = f"{state} {result.confidence[square]:.2f}"
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, cell / 155, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, cell / 155, color, 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Определение занятости клеток по снимку пустой доски")
    parser.add_argument("images", nargs="+", type=Path, help="снимки для проверки")
    parser.add_argument("--empty", required=True, type=Path, help="снимок пустой доски")
    parser.add_argument("--calibration", type=Path, default=CONFIG_PATH, help="калибровка доски")
    parser.add_argument("--threshold", type=float, default=8.0, help="порог занятости")
    parser.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                        help="смещение зоны проверки в долях клетки на выпрямленной доске")
    parser.add_argument("--compensate-lighting", action="store_true", help="учесть изменение освещения")
    parser.add_argument("--enhance-dark-contrast", action="store_true", help="учесть контраст тёмных фигур")
    parser.add_argument("--preview-dir", type=Path, help="папка для картинок с результатами")
    args = parser.parse_args()
    try:
        corners, image_size = load_calibration(args.calibration)
        reference = load_warped_board(args.empty, corners, image_size)
        detector = OccupancyDetector(
            reference, threshold=args.threshold, offset=tuple(args.offset),
            compensate_lighting=args.compensate_lighting, enhance_dark_contrast=args.enhance_dark_contrast,
        )
        if args.preview_dir is not None:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(args.images, start=1):
            board = load_warped_board(path, corners, image_size)
            result = detector.analyze(board)
            occupied = [square for square, value in result.occupied.items() if value]
            print(f"{path.name}: {len(occupied)} | {' '.join(occupied) or 'пусто'}")
            if args.preview_dir is not None:
                preview = draw_occupancy(board, result)
                success, encoded = cv2.imencode(".png", preview)
                if not success:
                    raise OSError(f"Не удалось создать картинку для {path}")
                (args.preview_dir / f"{index:02d}_{path.stem}.png").write_bytes(encoded.tobytes())
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        print(f"Ошибка определения занятости: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
