"""Qt controls for the camera, perspective and occupancy settings."""

from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from src.vision.board_transform import CORNER_ORDER, check_corners, draw_grid, load_calibration, save_calibration, warp_board
from src.vision.live_frames import LiveCameraFrames
from src.vision.occupancy import OccupancyDetector, draw_occupancy


class ImagePane(QWidget):
    selected = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(260, 240)
        self.image = QImage()

    def show_image(self, image):
        if image is None:
            self.image = QImage()
        else:
            height, width = image.shape[:2]
            self.image = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def image_rect(self):
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect((self.width() - size.width()) // 2, (self.height() - size.height()) // 2,
                     size.width(), size.height())

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        if not self.image.isNull():
            painter.drawImage(self.image_rect(), self.image)

    def mousePressEvent(self, event):
        rect = self.image_rect()
        if event.button() == Qt.MouseButton.LeftButton and not self.image.isNull() and rect.contains(event.position().toPoint()):
            self.selected.emit((event.position().x() - rect.x()) * self.image.width() / rect.width(),
                               (event.position().y() - rect.y()) * self.image.height() / rect.height())


class VisionOptions(QDialog):
    def __init__(self, settings, parent):
        super().__init__(parent)
        self.setWindowTitle("Настройки зрения")
        self.settings = settings
        layout = QFormLayout(self)
        self.numeric = {}
        self.flags = {}
        for label, key, default, low, high in (
            ("Уверенность (0–1)", "min_confidence", settings.min_confidence, 0, 1),
            ("Тайм-аут, с", "timeout", settings.timeout, 0.1, 120),
            ("Порог занятости", "occupancy_threshold", 8, 0.1, 254),
            ("Порог перемещения", "transition_threshold", 8, 0.1, 254),
            ("Порог замены фигуры", "replacement_threshold", 20, 0.1, 254),
            ("Порог движения кадра", "motion_threshold", 4, 0.1, 254),
            ("Согласие кадров, с", "consensus_seconds", 0.5, 0, 10),
            ("Согласие занятости (0,51–1)", "consensus_agreement", 0.7, 0.51, 1),
        ):
            field = QDoubleSpinBox()
            field.setRange(low, high)
            field.setValue(settings.options.get(key, default))
            self.numeric[key] = field
            layout.addRow(label, field)
        stable = QSpinBox()
        stable.setRange(2, 100)
        stable.setValue(settings.options.get("stable_frames", 3))
        self.numeric["stable_frames"] = stable
        layout.addRow("Стабильных кадров", stable)
        for label, key in (
            ("Компенсация света", "compensate_lighting"),
            ("Контраст тёмных фигур", "enhance_dark_contrast"),
            ("Выравнивание кадров", "align_frames"),
            ("Подбор зоны по начальной позиции", "fit_start"),
        ):
            box = QCheckBox()
            box.setChecked(settings.options.get(key, False))
            self.flags[key] = box
            layout.addRow(label, box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def accept(self):
        values = {key: field.value() for key, field in self.numeric.items()}
        confidence, timeout = values.pop("min_confidence"), values.pop("timeout")
        if values["transition_threshold"] > values["replacement_threshold"]:
            QMessageBox.warning(self, "Настройки зрения", "Порог замены должен быть не ниже порога перемещения.")
            return
        options = self.settings.options | values | {key: field.isChecked() for key, field in self.flags.items()}
        try:
            self.settings = replace(self.settings, min_confidence=confidence, timeout=timeout, options=options)
        except ValueError as error:
            QMessageBox.warning(self, "Настройки зрения", str(error))
            return
        super().accept()


class CameraPanel(QWidget):
    def __init__(self, settings, directory, changed):
        super().__init__()
        self.settings = settings
        self.directory = directory
        self.changed = changed
        self.source = None
        self.frame_id = -1
        self.photo = None
        self.points = []
        self.locked = False

        layout = QVBoxLayout(self)
        tools = QHBoxLayout()
        self.index = QSpinBox()
        self.index.setRange(0, 32)
        self.index.setValue(settings.index)
        self.index.valueChanged.connect(self._change_index)
        tools.addWidget(QLabel("Камера"))
        tools.addWidget(self.index)
        self.preview_button = self._button(tools, "Камера", self._toggle_preview)
        self.capture_button = self._button(tools, "Снять пустую доску", self._capture)
        self._button(tools, "Открыть фото…", self._open_photo)
        self._button(tools, "Открыть углы…", self._open_corners)
        self._button(tools, "Настройки зрения…", self._options)
        layout.addLayout(tools)

        images = QHBoxLayout()
        self.original = ImagePane()
        self.original.selected.connect(self._add_corner)
        self.warped = ImagePane()
        for title, image in (("Пустая доска", self.original), ("Выпрямленная сетка", self.warped)):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            column.addWidget(image, 1)
            images.addLayout(column, 1)
        layout.addLayout(images, 1)
        self.status = QLabel("Снимите пустую доску или откройте фото.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.undo = self._button(actions, "Убрать последний угол", self._undo_corner)
        self.verify_button = self._button(actions, "Проверить занятость", self._check_occupancy)
        self.save = self._button(actions, "Сохранить калибровку камеры", self._save)
        actions.addStretch()
        layout.addLayout(actions)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._preview)
        self.timer.start(100)
        try:
            if settings.empty_photo:
                self._load_photo(settings.empty_photo)
                if settings.corners:
                    self._load_corners(settings.corners)
        except (OSError, ValueError, cv2.error) as error:
            self.status.setText(str(error))
        self._refresh()

    def _button(self, layout, label, callback):
        button = QPushButton(label)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def _refresh(self):
        self.preview_button.setText("Остановить просмотр" if self.source is not None else "Включить предпросмотр")
        self.capture_button.setEnabled(self.source is not None)
        self.undo.setEnabled(bool(self.points))
        self.save.setEnabled(len(self.points) == 4 and self.photo is not None)
        self.verify_button.setEnabled(len(self.points) == 4 and self.photo is not None)
        self.setEnabled(not self.locked)

    def set_locked(self, locked):
        self.locked = locked
        self._refresh()

    def stop_preview(self):
        if self.source is not None:
            source, self.source = self.source, None
            try:
                source.close()
            finally:
                self._render()
                self._refresh()

    def _change_index(self, index):
        self.settings = replace(self.settings, index=index)
        self.changed()
        self._stop_with_status()

    def _stop_with_status(self):
        try:
            self.stop_preview()
        except TimeoutError as error:
            self.status.setText(str(error))

    def _toggle_preview(self):
        if self.source is not None:
            self._stop_with_status()
            return
        self.frame_id = -1
        self.source = LiveCameraFrames(self.index.value())
        self.status.setText("Ожидаю кадр с камеры.")
        self._refresh()

    def _preview(self):
        if self.source is None:
            return
        try:
            frame = self.source.latest()
        except OSError as error:
            self._stop_with_status()
            self.status.setText(str(error))
            return
        if frame is not None and frame.frame_id != self.frame_id:
            self.frame_id = frame.frame_id
            self.original.show_image(frame.image)

    def _capture(self):
        try:
            frame = self.source.latest()
            if frame is None:
                self.status.setText("Камера ещё не прислала кадр.")
                return
            self.stop_preview()
            self.photo = frame.image.copy()
            self.points.clear()
            self._render()
        except (OSError, TimeoutError) as error:
            self.status.setText(str(error))
        self._refresh()

    def _load_photo(self, path):
        photo = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if photo is None:
            raise ValueError("Не удалось прочитать изображение.")
        self.photo = photo
        self.points.clear()
        self._render()
        self._refresh()

    def _open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Пустая доска", "", "Изображения (*.png *.jpg *.jpeg *.bmp)")
        if path:
            try:
                self.stop_preview()
                self._load_photo(path)
            except (OSError, ValueError, cv2.error) as error:
                self.status.setText(str(error))

    def _load_corners(self, path):
        corners, size = load_calibration(Path(path))
        if self.photo is None or self.photo.shape[1::-1] != size:
            raise ValueError("Сначала откройте пустой кадр того же разрешения.")
        self.points = list(map(tuple, corners.tolist()))
        self._render()
        self._refresh()

    def _open_corners(self):
        path, _ = QFileDialog.getOpenFileName(self, "Загрузить углы камеры", "", "JSON (*.json)")
        if path:
            try:
                self.stop_preview()
                self._load_corners(path)
            except (OSError, ValueError) as error:
                self.status.setText(str(error))

    def _add_corner(self, x, y):
        if self.source is None and self.photo is not None and len(self.points) < 4:
            self.points.append((x, y))
            self._render()
            self._refresh()

    def _undo_corner(self):
        if self.points:
            self.points.pop()
            self._render()
            self._refresh()

    def _render(self):
        if self.photo is None:
            self.original.show_image(None)
            self.warped.show_image(None)
            return
        overlay = self.photo.copy()
        for name, (x, y) in zip(CORNER_ORDER, self.points):
            point = (round(x), round(y))
            cv2.circle(overlay, point, 6, (0, 180, 255), -1)
            cv2.putText(overlay, name, (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
        self.original.show_image(overlay)
        if len(self.points) == 4:
            try:
                self.warped.show_image(draw_grid(warp_board(self.photo, self.points)))
            except ValueError as error:
                self.warped.show_image(None)
                self.status.setText(str(error))
            else:
                self.status.setText("Проверьте положение сетки и сохраните калибровку.")
        else:
            self.warped.show_image(None)
            self.status.setText(f"Нажмите внешний угол {CORNER_ORDER[len(self.points)]} на кадре слева.")

    def _save(self):
        try:
            check_corners(self.points)
            if self.photo is None:
                raise ValueError("Сначала загрузите снимок пустой доски")
            ok, png = cv2.imencode(".png", self.photo)
            if not ok:
                raise OSError("Не удалось сохранить снимок пустой доски")
            self.directory.mkdir(parents=True, exist_ok=True)
            folder = Path(mkdtemp(prefix="camera-", dir=self.directory))
            corners, empty_photo = folder / "board.json", folder / "empty.png"
            save_calibration(self.points, self.photo.shape[1::-1], corners)
            empty_photo.write_bytes(png.tobytes())
        except (OSError, ValueError, cv2.error) as error:
            self.status.setText(str(error))
            return
        self.settings = replace(self.settings, corners=str(corners), empty_photo=str(empty_photo),
                                calibrated_index=self.index.value())
        self.changed()
        self.status.setText(f"Калибровка и пустой кадр сохранены в {folder.name}.")

    def _check_occupancy(self):
        try:
            if self.source is not None:
                frame = self.source.latest()
                if frame is None:
                    self.status.setText("Камера ещё не прислала кадр.")
                    return
                image = frame.image
            else:
                path, _ = QFileDialog.getOpenFileName(
                    self, "Снимок расставленных фигур", "", "Изображения (*.png *.jpg *.jpeg *.bmp)",
                )
                if not path:
                    return
                image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != self.photo.shape[:2]:
                raise ValueError("Снимок должен совпадать по разрешению с пустым кадром.")
            board = warp_board(image, self.points)
            reference = warp_board(self.photo, self.points)
            options = self.settings.options
            detector = OccupancyDetector(
                reference, threshold=options.get("occupancy_threshold", 8.0),
                offset=options.get("offset", (0.0, 0.0)),
                compensate_lighting=options.get("compensate_lighting", False),
                enhance_dark_contrast=options.get("enhance_dark_contrast", False),
            )
            result = detector.analyze(board)
            self.warped.show_image(draw_occupancy(board, result))
        except (OSError, ValueError, cv2.error) as error:
            self.status.setText(str(error))
            return
        unsure = sum(value < self.settings.min_confidence for value in result.confidence.values())
        self.status.setText(f"Занятых клеток: {sum(result.occupied.values())}. "
                            f"Ниже порога уверенности: {unsure}.")

    def _options(self):
        dialog = VisionOptions(self.settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings = dialog.settings
            self.changed()
