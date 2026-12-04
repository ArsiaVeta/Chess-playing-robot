import argparse
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.common.squares import square_to_image_rc
from src.vision.board_transform import CONFIG_PATH, draw_grid, load_calibration, load_warped_board
from src.vision.cell_comparison import CellComparator
from src.vision.occupancy import OccupancyDetector


@dataclass(frozen=True)
class ChangeResult:
    changed_squares: frozenset[str]
    scores: dict[str, float]


def detect_changes(
    before: np.ndarray,
    after: np.ndarray,
    occupancy: OccupancyDetector,
    *,
    transition_threshold: float = 8.0,
    replacement_threshold: float = 20.0,
) -> ChangeResult:
    before_occupied = occupancy.analyze(before).occupied
    after_occupied = occupancy.analyze(after).occupied
    scores = CellComparator(
        before, occupancy.offset, compensate_lighting=occupancy.compensate_lighting
    ).compare(after)
    changed = changed_from_scores(
        scores, before_occupied, after_occupied,
        transition_threshold=transition_threshold, replacement_threshold=replacement_threshold,
    )
    return ChangeResult(changed, scores)


def changed_from_scores(
    scores: Mapping[str, float],
    before_occupied: Mapping[str, bool],
    after_occupied: Mapping[str, bool],
    *,
    transition_threshold: float,
    replacement_threshold: float,
) -> frozenset[str]:
    if not 0 < transition_threshold <= replacement_threshold < 255:
        raise ValueError("Нужно 0 < порог смены занятости ≤ порог замены фигуры < 255")
    changed = set()
    for square, score in scores.items():
        was_occupied = before_occupied[square]
        is_occupied = after_occupied[square]
        if was_occupied != is_occupied and score >= transition_threshold:
            changed.add(square)
        elif was_occupied and is_occupied and score >= replacement_threshold:
            changed.add(square)
    return frozenset(changed)


def draw_changes(board: np.ndarray, result: ChangeResult) -> np.ndarray:
    canvas = draw_grid(board)
    cell = canvas.shape[0] / 8
    for square in sorted(result.changed_squares):
        row, col = square_to_image_rc(square)
        p0 = (round(col * cell) + 2, round(row * cell) + 2)
        p1 = (round((col + 1) * cell) - 2, round((row + 1) * cell) - 2)
        label = f"{result.scores[square]:.1f}"
        origin = (p0[0] + round(0.08 * cell), p1[1] - round(0.12 * cell))
        color = (0, 165, 255)
        cv2.rectangle(canvas, p0, p1, color, 3)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, cell / 155, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, cell / 155, color, 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение клеток доски до и после хода")
    parser.add_argument("before", type=Path, help="снимок до хода")
    parser.add_argument("after", type=Path, help="снимок после хода")
    parser.add_argument("--empty", required=True, type=Path, help="снимок пустой доски")
    parser.add_argument("--calibration", type=Path, default=CONFIG_PATH, help="калибровка доски")
    parser.add_argument("--occupancy-threshold", type=float, default=8.0)
    parser.add_argument("--transition-threshold", type=float, default=8.0)
    parser.add_argument("--replacement-threshold", type=float, default=20.0)
    parser.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"))
    parser.add_argument("--compensate-lighting", action="store_true", help="учесть изменение освещения")
    parser.add_argument("--enhance-dark-contrast", action="store_true", help="учесть контраст тёмных фигур")
    parser.add_argument("--preview", type=Path, help="куда сохранить картинку до и после в PNG")
    args = parser.parse_args()
    try:
        corners, image_size = load_calibration(args.calibration)
        reference = load_warped_board(args.empty, corners, image_size)
        before = load_warped_board(args.before, corners, image_size)
        after = load_warped_board(args.after, corners, image_size)
        occupancy = OccupancyDetector(
            reference, threshold=args.occupancy_threshold, offset=tuple(args.offset),
            compensate_lighting=args.compensate_lighting, enhance_dark_contrast=args.enhance_dark_contrast,
        )
        result = detect_changes(
            before, after, occupancy,
            transition_threshold=args.transition_threshold,
            replacement_threshold=args.replacement_threshold,
        )
        print(f"Изменились: {' '.join(sorted(result.changed_squares)) or 'нет'}")
        if args.preview is not None:
            panel = np.hstack((draw_changes(before, result), draw_changes(after, result)))
            success, data = cv2.imencode(".png", panel)
            if not success:
                raise OSError("Не удалось создать картинку изменений")
            args.preview.parent.mkdir(parents=True, exist_ok=True)
            args.preview.write_bytes(data.tobytes())
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        print(f"Ошибка сравнения снимков: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
