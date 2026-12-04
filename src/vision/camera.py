import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from time import time

import cv2
import numpy as np


@dataclass(frozen=True, eq=False)
class Frame:
    image: np.ndarray
    frame_id: int
    timestamp: float


class FrameSource(ABC):
    def __init__(self) -> None:
        self._closed = False
        self._next_id = 0

    def read(self) -> Frame | None:
        if self._closed:
            raise RuntimeError("Источник кадров закрыт")

        image = self._read_image()
        if image is None:
            return None

        frame = Frame(image, self._next_id, time())
        self._next_id += 1
        return frame

    @abstractmethod
    def _read_image(self) -> np.ndarray | None:
        raise NotImplementedError

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Источник кадров закрыт")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class ImageFolderSource(FrameSource):
    def __init__(self, folder: str | Path) -> None:
        super().__init__()
        folder = Path(folder)
        if not folder.is_dir():
            raise NotADirectoryError(f"Нет папки со снимками: {folder}")

        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        paths = sorted(
            (path for path in folder.iterdir()
             if path.is_file() and path.suffix.lower() in extensions),
            key=lambda path: path.name,
        )
        if not paths:
            raise FileNotFoundError(f"В папке нет снимков: {folder}")

        self._paths = iter(paths)

    def _read_image(self) -> np.ndarray | None:
        path = next(self._paths, None)
        if path is None:
            return None

        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise OSError(f"Не удалось прочитать снимок: {path}")
        return image


class _CaptureSource(FrameSource):
    def __init__(self, source: int | str, description: str) -> None:
        super().__init__()
        self._capture = cv2.VideoCapture(source)
        if not self._capture.isOpened():
            self.close()
            raise OSError(f"Не удалось открыть {description}")

    def _read_image(self) -> np.ndarray | None:
        success, image = self._capture.read()
        return image if success else None

    def close(self) -> None:
        if not self._closed:
            self._capture.release()
            super().close()


class CameraSource(_CaptureSource):
    def __init__(self, index: int = 0) -> None:
        super().__init__(index, f"камеру с номером {index}")

    def _read_image(self) -> np.ndarray:
        image = super()._read_image()
        if image is None:
            raise OSError("Не удалось получить кадр с камеры")
        return image


class VideoSource(_CaptureSource):
    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Видеофайл не найден: {path}")
        super().__init__(str(path), f"видеофайл: {path}")
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.frames_per_second = fps if math.isfinite(fps) and fps > 0 else None
        self.exhausted = False

    def _read_image(self) -> np.ndarray | None:
        if self.exhausted:
            return None
        image = super()._read_image()
        self.exhausted = image is None
        return image

    def advance_to(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Время кадра должно быть неотрицательным")
        if self.frames_per_second is None:
            raise ValueError("Не удалось определить частоту кадров видео")
        index = math.ceil(seconds * self.frames_per_second)
        if index < self._next_id:
            raise ValueError("Метка записанного ответа находится раньше текущего кадра")
        while self._next_id < index:
            if self.read() is None:
                raise ValueError("Видео закончилось до указанной метки")
