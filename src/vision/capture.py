import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

from src.vision.camera import CameraSource, Frame


WINDOW = "Board camera | S: save | Esc: quit"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "captures"


def save_snapshot(frame: Frame, output: Path) -> Path:
    success, data = cv2.imencode(".png", frame.image)
    if not success:
        raise OSError("Не удалось закодировать снимок в PNG")

    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.fromtimestamp(frame.timestamp).strftime("%Y%m%d_%H%M%S_%f")
    path = output / f"{timestamp}_{frame.frame_id:06d}.png"
    with path.open("xb") as file:
        file.write(data.tobytes())
    return path


def _window_is_open() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def run(camera: int, output: Path) -> None:
    with CameraSource(camera) as source:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            while True:
                frame = source.read()
                cv2.imshow(WINDOW, frame.image)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or not _window_is_open():
                    return
                if key in (ord("s"), ord("S")):
                    print(f"Снимок сохранён: {save_snapshot(frame, output)}", flush=True)
        finally:
            cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Просмотр камеры и съёмка шахматной доски")
    parser.add_argument("--camera", type=int, default=0, help="номер камеры, по умолчанию 0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="папка для снимков")
    args = parser.parse_args()
    try:
        run(args.camera, args.output)
    except (OSError, cv2.error) as error:
        print(f"Ошибка съёмки: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
