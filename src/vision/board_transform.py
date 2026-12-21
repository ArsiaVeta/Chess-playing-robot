import json
from pathlib import Path

import cv2
import numpy as np

from src.common.squares import ALL_SQUARES, image_rc_to_square, square_to_image_rc

CORNER_ORDER = ("a1", "h1", "h8", "a8")
DEFAULT_SIZE = 800
DEFAULT_MARGIN = 0.15
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "board.json"


def _image_size(size) -> tuple[int, int]:
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0 for v in size)):
        raise ValueError("Разрешение кадра должно содержать два положительных целых числа")
    return int(size[0]), int(size[1])


def check_corners(corners, image_size=None) -> np.ndarray:
    try:
        raw = np.asarray(corners)
        if raw.dtype.kind not in "iuf":
            raise ValueError
        points = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Углы должны быть четырьмя парами чисел") from error
    if points.shape != (4, 2):
        raise ValueError(f"Нужно ровно 4 угла (x, y) в порядке {CORNER_ORDER}, получено {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError("Координаты углов должны быть конечными числами")
    if image_size is not None:
        width, height = _image_size(image_size)
        # Boundary coordinates at exactly width and height are legitimate for an
        # uncropped board covering the full image.
        if np.any(points < 0) or np.any(points > (width, height)):
            raise ValueError(f"Углы выходят за границы кадра {width}×{height}")
    contour = points.reshape(-1, 1, 2)
    if cv2.contourArea(contour) < 100 or not cv2.isContourConvex(contour):
        raise ValueError(
            f"Углы не образуют выпуклый четырёхугольник: проверь порядок {CORNER_ORDER}"
        )
    return points


def warp_board(image: np.ndarray, corners, size: int = DEFAULT_SIZE) -> np.ndarray:
    src = check_corners(corners, image.shape[1::-1])
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 8:
        raise ValueError("Размер выпрямленной доски должен быть целым числом от 8 пикселей")
    dst = np.array([[0, size], [size, size], [size, 0], [0, 0]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (size, size))


def find_board_corners(image: np.ndarray) -> np.ndarray:
    """Estimate the outer playing grid from 49 internal intersections.

    The first result is merely the apparent lower left. An unmarked board
    cannot identify a1 unambiguously, so the operator sets the orientation.
    """
    height, width = image.shape[:2]
    factor = min(1.0, 1280 / max(height, width))
    sample = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else image
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if sample.ndim == 3 else sample
    if min(gray.shape) < 64 or gray.dtype != np.uint8:
        raise ValueError("Для поиска сетки нужен более крупный снимок пустой доски")
    found, pixels = cv2.findChessboardCornersSB(gray, (7, 7), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        raise ValueError("Не вижу сетку 8×8. Проверьте освещение, уберите фигуры или укажите углы вручную.")
    pixels = pixels.reshape(-1, 2)
    grid = np.mgrid[1:8, 1:8].T.reshape(-1, 2).astype(np.float32)
    transform, _ = cv2.findHomography(grid, pixels)
    if transform is None:
        raise ValueError("Не удалось восстановить перспективу доски")
    projected = cv2.perspectiveTransform(grid[:, None], transform).reshape(-1, 2)
    # Reject badly distorted or ambiguous grids instead of extending a bad fit.
    steps = np.diff(pixels.reshape(7, 7, 2), axis=1)
    tolerance = max(2.0, 0.1 * np.median(np.linalg.norm(steps, axis=2)))
    if np.max(np.linalg.norm(projected - pixels, axis=1)) > tolerance:
        raise ValueError("Линии сетки искажены. Проверьте плоскость доски и укажите углы вручную.")
    outer = np.float32([[[0, 8], [8, 8], [8, 0], [0, 0]]])
    corners = cv2.perspectiveTransform(outer, transform).reshape(4, 2)
    corners = (corners + 0.5) * (width / gray.shape[1], height / gray.shape[0]) - 0.5
    # A full-frame photo can yield half-pixel estimates just outside the image.
    if np.any(corners < -1) or np.any(corners > (width + 1, height + 1)):
        raise ValueError("Внешние углы доски выходят за кадр. Отодвиньте камеру.")
    corners = check_corners(np.clip(corners, 0, (width, height)), (width, height))
    if cv2.contourArea(corners, oriented=True) > 0:
        corners = corners[::-1]
    first = np.argmin(corners[:, 0] / width - corners[:, 1] / height)
    return np.roll(corners, -first, axis=0)


def _cell_bounds(size: int, row: int, col: int, margin: float) -> tuple[int, int, int, int]:
    cell = size / 8
    pad = cell * margin
    y0 = round(row * cell + pad)
    y1 = round((row + 1) * cell - pad)
    x0 = round(col * cell + pad)
    x1 = round((col + 1) * cell - pad)
    return y0, y1, x0, x1


def split_cells(warped: np.ndarray, margin: float = DEFAULT_MARGIN) -> dict[str, np.ndarray]:
    height, width = warped.shape[:2]
    if height != width:
        raise ValueError(f"Выпрямленная доска должна быть квадратной, получено {width}x{height}")
    if not 0 <= margin < 0.5:
        raise ValueError(f"margin должен быть в [0, 0.5), получено {margin}")
    cells = {}
    for square in ALL_SQUARES:
        row, col = square_to_image_rc(square)
        y0, y1, x0, x1 = _cell_bounds(height, row, col, margin)
        cells[square] = warped[y0:y1, x0:x1]
    return cells


def draw_grid(warped: np.ndarray) -> np.ndarray:
    canvas = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR) if warped.ndim == 2 else warped.copy()
    size = canvas.shape[0]
    cell = size / 8
    for i in range(9):
        p = round(i * cell)
        cv2.line(canvas, (p, 0), (p, size), (0, 255, 0), 1)
        cv2.line(canvas, (0, p), (size, p), (0, 255, 0), 1)
    scale = cell / 150
    for row in range(8):
        for col in range(8):
            org = (round(col * cell + cell * 0.08), round(row * cell + cell * 0.3))
            label = image_rc_to_square(row, col)
            cv2.putText(canvas, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_calibration(corners, image_size: tuple[int, int], path: Path = CONFIG_PATH) -> None:
    points = check_corners(corners, image_size)
    data = {
        "corner_order": list(CORNER_ORDER),
        "corners": points.tolist(),
        "image_size": [int(image_size[0]), int(image_size[1])],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_calibration(path: Path = CONFIG_PATH) -> tuple[np.ndarray, tuple[int, int]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла калибровки {path}. Сначала запусти: python -m src.vision.calibrate <фото>"
        )
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("В файле калибровки ожидается объект с углами и размером кадра")
    if data.get("corner_order") != list(CORNER_ORDER):
        raise ValueError(f"Неожиданный порядок углов в {path}: {data.get('corner_order')}")
    size = _image_size(data.get("image_size"))
    return check_corners(data.get("corners"), size), size


def read_image(path: Path | str) -> np.ndarray:
    """Decode from bytes so non-ASCII Windows file names work with all OpenCV builds."""
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise OSError(f"Не удалось прочитать снимок: {path}")
    return image


def load_warped_board(path: Path, corners: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    image = read_image(path)
    if image.shape[1::-1] != image_size:
        raise ValueError(f"Размер снимка {path} не совпадает с размером при калибровке: {image_size}")
    return warp_board(image, corners)
