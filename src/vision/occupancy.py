import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.common.squares import ALL_SQUARES, square_to_image_rc
from src.vision.board_transform import CONFIG_PATH, draw_grid, load_calibration, split_cells, warp_board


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
    ) -> None:
        _check_board(empty_board)
        if not 0 < threshold < 255:
            raise ValueError("Порог должен быть больше 0 и меньше 255")
        if len(offset) != 2 or any(not math.isfinite(value) or abs(value) > 0.2 for value in offset):
            raise ValueError("Смещение X и Y должно быть в пределах от −0.2 до 0.2")

        self.threshold = threshold
        self._empty = _blur(empty_board)
        self._masks = {}
        for square, cell in split_cells(empty_board, margin=0).items():
            height, width = cell.shape[:2]
            y, x = np.ogrid[:height, :width]
            dx = (x + 0.5) / width - 0.5 - offset[0]
            dy = (y + 0.5) / height - 0.5 - offset[1]
            self._masks[square] = dx**2 + dy**2 <= 0.3**2

    def analyze(self, board: np.ndarray) -> OccupancyResult:
        _check_board(board)
        if board.shape != self._empty.shape:
            raise ValueError("Размер выпрямленного кадра не совпадает с размером пустой доски")

        difference = cv2.absdiff(_blur(board), self._empty).mean(axis=2)
        cells = split_cells(difference, margin=0)
        scores = {
            square: float(np.median(cell[self._masks[square]]))
            for square, cell in cells.items()
        }
        occupied = {square: score >= self.threshold for square, score in scores.items()}
        confidence = {
            square: 0.5 + 0.5 * min(1.0, abs(score - self.threshold) / self.threshold)
            for square, score in scores.items()
        }
        return OccupancyResult(occupied, confidence, scores)


def _check_board(board: np.ndarray) -> None:
    if (
        board.ndim != 3 or board.shape[2] != 3 or board.dtype != np.uint8
        or board.shape[0] != board.shape[1] or board.shape[0] < 32
    ):
        raise ValueError("Ожидается квадратное BGR-изображение uint8 размером от 32×32")


def _blur(board: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(board, (5, 5), 0)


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


def _load_board(path: Path, corners: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise OSError(f"Не удалось прочитать снимок: {path}")
    if image.shape[1::-1] != image_size:
        raise ValueError(f"Размер снимка {path} не совпадает с размером при калибровке: {image_size}")
    return warp_board(image, corners)


def main() -> int:
    parser = argparse.ArgumentParser(description="Определение занятости клеток по снимку пустой доски")
    parser.add_argument("images", nargs="+", type=Path, help="снимки для проверки")
    parser.add_argument("--empty", required=True, type=Path, help="снимок пустой доски")
    parser.add_argument("--calibration", type=Path, default=CONFIG_PATH, help="калибровка доски")
    parser.add_argument("--threshold", type=float, default=8.0, help="порог занятости")
    parser.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                        help="смещение зоны проверки в долях клетки на выпрямленной доске")
    parser.add_argument("--preview-dir", type=Path, help="папка для картинок с результатами")
    args = parser.parse_args()
    try:
        corners, image_size = load_calibration(args.calibration)
        reference = _load_board(args.empty, corners, image_size)
        detector = OccupancyDetector(reference, threshold=args.threshold, offset=tuple(args.offset))
        if args.preview_dir is not None:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(args.images, start=1):
            board = _load_board(path, corners, image_size)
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
