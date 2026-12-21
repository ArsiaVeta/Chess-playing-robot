from threading import Condition, Thread
from time import monotonic

from src.vision.camera import CameraSource, Frame


class LiveCameraFrames:
    def __init__(self, index: int = 0) -> None:
        self._condition = Condition()
        self._closed = False
        self._error: Exception | None = None
        self._latest: tuple[float, Frame] | None = None
        self._last_delivered = -1
        self._worker = Thread(target=self._capture, args=(index,), daemon=True)
        self._worker.start()

    def _capture(self, index: int) -> None:
        try:
            with CameraSource(index) as camera:
                while True:
                    with self._condition:
                        if self._closed:
                            return
                    started = monotonic()
                    frame = camera.read()
                    if frame is None:
                        raise OSError("Камера перестала выдавать кадры")
                    with self._condition:
                        if self._closed:
                            return
                        self._latest = started, frame
                        self._condition.notify_all()
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def read_fresh(self, not_before: float, *, deadline: float) -> Frame:
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("Источник кадров закрыт")
                if self._error is not None:
                    raise OSError("Не удалось получить кадр с камеры") from self._error
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Камера не выдала свежий кадр вовремя")
                if self._latest is not None:
                    started, frame = self._latest
                    if started > not_before and frame.frame_id > self._last_delivered:
                        self._last_delivered = frame.frame_id
                        return frame
                self._condition.wait(remaining)

    def latest(self) -> Frame | None:
        """Return the preview frame without consuming it for move detection."""
        with self._condition:
            if self._closed:
                raise OSError("Источник кадров закрыт")
            if self._error is not None:
                raise OSError("Не удалось получить кадр с камеры") from self._error
            if self._latest is None:
                return None
            started, frame = self._latest
            if monotonic() - started > 2.0:
                raise TimeoutError("Камера не обновляла кадр больше двух секунд. Запустите просмотр заново.")
            return frame

    def request_stop(self) -> None:
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()

    def close(self) -> None:
        self.request_stop()
        self._worker.join(timeout=1.0)
        if self._worker.is_alive():
            raise TimeoutError("Камера ещё не завершила чтение кадра")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
