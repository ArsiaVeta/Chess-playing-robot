"""Qt controls for the camera, perspective and occupancy settings."""

from dataclasses import replace
from math import hypot
from pathlib import Path
from tempfile import mkdtemp

import chess
import cv2
from PySide6.QtCore import QPointF, QRect, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from src.common.squares import image_rc_to_square, square_to_image_rc
from src.vision.board_alignment import BoardAligner
from src.vision.board_transform import (
    CORNER_ORDER, check_corners, draw_grid, find_board_corners, load_calibration, read_image,
    save_calibration, warp_board,
)
from src.vision.live_frames import LiveCameraFrames
from src.vision.occupancy import OccupancyDetector, draw_occupancy
from src.robot.workbench_ui import set_badge


class ImagePane(QWidget):
    selected = Signal(float, float)
    dragged = Signal(float, float)
    nudged = Signal(int, int)
    undo_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(260, 240)
        self.image = QImage()
        self.markers = ()
        self.active = None
        self.orientation_needed = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.CrossCursor)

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
        painter.fillRect(self.rect(), QColor("#192736"))
        if self.image.isNull():
            painter.setPen(QColor("#c1d0df"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.accessibleDescription())
            return
        rect = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, self.image)
        if self.markers:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            coords = QPolygonF([QPointF(rect.x() + x * rect.width() / self.image.width(),
                                        rect.y() + y * rect.height() / self.image.height())
                                for x, y in self.markers])
            painter.setPen(QPen(QColor("#33ebcb"), 2))
            if len(coords) == 4:
                painter.drawPolygon(coords)
            else:
                painter.drawPolyline(coords)
            for i, point in enumerate(coords):
                color = QColor("#ffc45c" if i == self.active else "#69ffe6")
                painter.setPen(QPen(QColor("#0d2832"), 2))
                painter.setBrush(color)
                painter.drawEllipse(point, 5, 5)
                box = QRect(max(0, min(self.width() - 26, round(point.x()) + 6)),
                            max(0, min(self.height() - 20, round(point.y()) - 20)), 26, 20)
                painter.fillRect(box, QColor("#0d2832"))
                painter.setPen(color)
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, "?" if self.orientation_needed else CORNER_ORDER[i])

    def _emit(self, signal, position):
        rect = self.image_rect()
        if not self.image.isNull() and rect.contains(position.toPoint()):
            x = (position.x() - rect.x()) * self.image.width() / rect.width()
            y = (position.y() - rect.y()) * self.image.height() / rect.height()
            signal.emit(max(0, x), max(0, y))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._emit(self.selected, event.position())
        elif event.button() == Qt.MouseButton.RightButton:
            self.undo_requested.emit()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._emit(self.dragged, event.position())

    def keyPressEvent(self, event):
        directions = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                      Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if event.key() in directions:
            dx, dy = directions[event.key()]
            step = 5 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
            self.nudged.emit(dx * step, dy * step)
        else:
            super().keyPressEvent(event)


class VisionOptions(QDialog):
    def __init__(self, settings, parent):
        super().__init__(parent)
        self.setWindowTitle("Настройки зрения")
        self.settings = settings
        main = QVBoxLayout(self)
        tabs = QTabWidget()
        main.addWidget(tabs)
        primary, advanced = QWidget(), QWidget()
        tabs.addTab(primary, "Распознавание")
        tabs.addTab(advanced, "Стабильность и смещение")
        layout, extra = QFormLayout(primary), QFormLayout(advanced)
        self.setMinimumWidth(435)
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
            ("Площадь перекрытия, клеток", "obstruction_area", 2.75, 0.01, 64),
        ):
            field = QDoubleSpinBox()
            field.setDecimals(3)
            field.setSingleStep(0.01 if high == 1 else 0.1)
            value = settings.options.get(key, default)
            field.setRange(min(low, value), max(high, value))
            field.setValue(value)
            self.numeric[key] = field
            form = extra if key in ("motion_threshold", "consensus_seconds", "consensus_agreement",
                                    "obstruction_area") else layout
            form.addRow(label, field)
        stable = QSpinBox()
        stable.setRange(2, max(100, settings.options.get("stable_frames", 3)))
        stable.setValue(settings.options.get("stable_frames", 3))
        self.numeric["stable_frames"] = stable
        extra.addRow("Стабильных кадров", stable)
        self.offset = []
        for axis, current in zip("XY", settings.options.get("offset", (0.0, 0.0))):
            field = QDoubleSpinBox()
            field.setRange(-0.2, 0.2)
            field.setSingleStep(0.01)
            field.setValue(current)
            extra.addRow(f"Смещение {axis}, доля клетки", field)
            self.offset.append(field)
        self.keep = QDoubleSpinBox()
        self.keep.setRange(0.49, 1.0)
        self.keep.setSingleStep(0.01)
        self.keep.setSpecialValueText("Выкл.")
        self.keep.setValue(settings.options.get("keep_unchanged_below") or 0.49)
        self.keep.setToolTip("Сохранять прежнюю занятость при слабом изменении и уверенности ниже порога.")
        extra.addRow("Сохранять занятость ниже", self.keep)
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
        hint = QLabel("Сначала проверьте снимок фигур на вкладке «Камера». "
                      "Уверенность применяется ко всем 64 клеткам. "
                      "Подбор зоны требует точного совпадения с начальной позицией FEN.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addRow(hint)
        hint = QLabel("Положительное смещение направлено вправо и вниз на выпрямленной доске. "
                      "Интервал согласия 0 отключает проверку по времени.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        extra.addRow(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        main.addWidget(buttons)

    def accept(self):
        values = {key: field.value() for key, field in self.numeric.items()}
        confidence, timeout = values.pop("min_confidence"), values.pop("timeout")
        if values["transition_threshold"] > values["replacement_threshold"]:
            QMessageBox.warning(self, "Настройки зрения", "Порог замены должен быть не ниже порога перемещения.")
            return
        options = self.settings.options | values | {key: field.isChecked() for key, field in self.flags.items()}
        options["offset"] = tuple(field.value() for field in self.offset)
        options["keep_unchanged_below"] = self.keep.value() if self.keep.value() >= 0.5 else None
        try:
            self.settings = replace(self.settings, min_confidence=confidence, timeout=timeout, options=options)
        except ValueError as error:
            QMessageBox.warning(self, "Настройки зрения", str(error))
            return
        super().accept()


class CameraPanel(QWidget):
    def __init__(self, settings, directory, changed, *, executor=None, fen=None):
        super().__init__()
        self.settings = settings
        self.directory = directory
        self.changed = changed
        self._executor = executor
        self._analysis = None
        self._fen = fen or (lambda: chess.STARTING_FEN)
        self._saved_files = None
        self._live_size = None
        self._saved_photo = None
        self._saved_points = ()
        self._orientation_needed = False
        self._active = None
        self._dragging = False
        self._history = []
        self._occupancy = None
        self._expected = None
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
        self._button(tools, "Фото…", self._open_photo)
        self.open_corners = self._button(tools, "Углы…", self._open_corners)
        self._button(tools, "Настройки зрения…", self._options)
        tools.addStretch()
        self.badge = QLabel()
        tools.addWidget(self.badge)
        layout.addLayout(tools)

        edit = QHBoxLayout()
        self.detect = self._button(edit, "Найти сетку", self._detect)
        self.rotate = self._button(edit, "Поворот на 90°", self._rotate)
        self.mirror = self._button(edit, "Отразить", self._mirror)
        self.undo = self._button(edit, "Отменить", self._undo_corner)
        self.reset = self._button(edit, "Убрать углы", self._reset_points)
        self.restore = self._button(edit, "Вернуть сохранённое", self._restore)
        edit.addStretch()
        layout.addLayout(edit)

        images = QHBoxLayout()
        self.original = ImagePane()
        self.original.setAccessibleName("Исходный снимок")
        self.original.setAccessibleDescription("Откройте фото или включите камеру")
        self.original.selected.connect(self._add_corner)
        self.original.dragged.connect(self._drag_corner)
        self.original.nudged.connect(self._nudge_corner)
        self.original.undo_requested.connect(self._undo_corner)
        self.warped = ImagePane()
        self.warped.setAccessibleName("Выпрямленная доска")
        self.warped.setAccessibleDescription("Здесь появится сетка 8×8")
        self.warped.selected.connect(self._inspect_square)
        for title, image in (("Исходный кадр", self.original), ("Вид сверху", self.warped)):
            column = QVBoxLayout()
            label = QLabel(title)
            label.setObjectName("muted")
            column.addWidget(label)
            column.addWidget(image, 1)
            images.addLayout(column, 1)
        layout.addLayout(images, 1)
        self.status = QLabel("Снимите пустую доску или откройте фото.")
        self.status.setObjectName("status")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        self.verify_button = self._button(actions, "Проверить занятость", self._check_occupancy)
        self.grid = self._button(actions, "Показать сетку", self._grid)
        self.info = QLabel()
        self.info.setObjectName("muted")
        actions.addWidget(self.info)
        actions.addStretch()
        self.save = self._button(actions, "Сохранить калибровку камеры", self._save)
        self.save.setProperty("role", "primary")
        layout.addLayout(actions)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._preview)
        self._restore()

    def _button(self, layout, label, callback):
        button = QPushButton(label)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    @property
    def busy(self):
        return self._analysis is not None

    def restore_settings(self, settings):
        if self.busy or self.source is not None:
            raise ValueError("Завершите просмотр и обработку снимка перед заменой профиля.")
        self.settings = settings
        with QSignalBlocker(self.index):
            self.index.setValue(settings.index)
        self._restore()

    @property
    def dirty(self):
        return (self._orientation_needed or self.photo is not self._saved_photo
                or tuple(self.points) != self._saved_points)

    def _file_stamp(self):
        paths = (Path(self.settings.corners), Path(self.settings.empty_photo))
        return tuple((s.st_size, s.st_mtime_ns) for s in (path.stat() for path in paths))

    def ensure_ready(self):
        if self._analysis is not None:
            raise ValueError("Дождитесь обработки снимка камеры.")
        if self.dirty:
            raise ValueError("На вкладке «Камера» сохраните правки или верните сохранённую калибровку.")
        if self.settings.calibrated_index not in (None, self.settings.index):
            raise ValueError("Для выбранной камеры нужна своя калибровка.")
        if not self._saved_files or self.photo is None or len(self.points) != 4:
            raise ValueError("Сохраните углы и кадр пустой доски на вкладке «Камера».")
        if self._live_size is not None and self._live_size != self.photo.shape[:2]:
            raise ValueError("Размер кадра отличается от калибровки. Снимите пустую доску заново.")
        if self._file_stamp() != self._saved_files:
            raise ValueError("Файлы камеры изменились. Нажмите «Вернуть сохранённое» и проверьте сетку.")

    def _remember_saved(self):
        self._saved_files = self._file_stamp()
        self._saved_photo = self.photo
        self._saved_points = tuple(self.points)
        self._history.clear()

    def _restore(self):
        self._stop_with_status()
        self.photo = self._saved_photo = self._saved_files = None
        self._saved_points = ()
        self._reset_editor()
        self._render()
        try:
            if self.settings.calibrated_index not in (None, self.settings.index):
                self.status.setText(f"Углы сохранены для камеры {self.settings.calibrated_index}. "
                                    "Верните её номер или заново снимите пустую доску.")
            elif self.settings.empty_photo:
                self._load_photo(self.settings.empty_photo)
                if self.settings.corners:
                    self._load_corners(self.settings.corners)
                    self._remember_saved()
                    self.status.setText("Калибровка загружена. Проверьте сетку перед игрой.")
        except (OSError, ValueError, cv2.error) as error:
            self.status.setText(str(error))
        self._refresh()

    def _refresh(self):
        live = self.source is not None
        editing = self.photo is not None and not live
        complete = len(self.points) == 4 and self.photo is not None
        if complete:
            try:
                check_corners(self.points, self.photo.shape[1::-1])
            except ValueError:
                complete = False
        self.preview_button.setText("Остановить просмотр" if live else "Включить предпросмотр")
        self.capture_button.setEnabled(live)
        self.open_corners.setEnabled(self.photo is not None)
        self.detect.setEnabled(editing)
        self.undo.setEnabled(editing and bool(self._history))
        self.reset.setEnabled(editing and bool(self.points))
        self.rotate.setEnabled(not live and complete)
        self.mirror.setEnabled(not live and complete)
        self.restore.setEnabled(bool(self.settings.empty_photo) or self.dirty)
        self.save.setEnabled(not live and complete and not self._orientation_needed)
        self.verify_button.setEnabled(complete and not self._orientation_needed)
        self.grid.setEnabled(self._occupancy is not None)
        self.setEnabled(not self.locked and self._analysis is None)
        if self.dirty:
            set_badge(self.badge, "Есть правки", False)
        elif self._saved_files:
            set_badge(self.badge, "Сохранено", True)
        else:
            set_badge(self.badge, "Нет калибровки", False)
        if live or self._analysis is not None:
            if not self.timer.isActive():
                self.timer.start(100)
        else:
            self.timer.stop()

    def set_locked(self, locked):
        if self.locked != locked:
            self.locked = locked
            self._refresh()

    def stop_preview(self):
        if self.source is not None:
            source, self.source = self.source, None
            try:
                source.close()
            finally:
                self._live_size = None
                self._render()
                self._refresh()

    def _discard_allowed(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self, "Сменить кадр?", "Несохранённые углы и снимок будут заменены.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Ok

    def _change_index(self, index):
        if not self._discard_allowed():
            with QSignalBlocker(self.index):
                self.index.setValue(self.settings.index)
            return
        origin = self.settings.calibrated_index
        if origin is None and (self.settings.corners or self.settings.empty_photo):
            origin = self.settings.index
        self.settings = replace(self.settings, index=index, calibrated_index=origin)
        self._restore()
        self.changed()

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
        self.original.markers = ()
        self.original.show_image(None)
        self.warped.show_image(None)
        self._occupancy = None
        self.status.setText("Ожидаю кадр с камеры.")
        self._refresh()

    def _preview(self):
        if self._analysis is not None:
            future, callback = self._analysis
            if future.done():
                self._analysis = None
                try:
                    callback(future.result())
                except (ValueError, OSError, cv2.error) as error:
                    self.status.setText(str(error))
                self._refresh()
            return
        if self.source is None:
            return
        try:
            frame = self.source.latest()
        except OSError as error:
            self._stop_with_status()
            self.status.setText(str(error))
            return
        if frame is None or frame.frame_id == self.frame_id:
            return
        first = self.frame_id < 0
        self.frame_id = frame.frame_id
        self._live_size = frame.image.shape[:2]
        self.original.show_image(frame.image)
        height, width = frame.image.shape[:2]
        if self._occupancy is None:
            self.info.setText(f"{width} × {height}   ·   кадр {frame.frame_id}")
        if first:
            self.status.setText("Предпросмотр. Для новой калибровки снимите пустую доску.")
        if self.photo is not None and self.photo.shape[:2] != frame.image.shape[:2]:
            self.warped.show_image(None)
            self.status.setText("Размер кадра отличается от калибровки. Снимите пустую доску заново.")
        elif self.verify_button.isEnabled() and self._occupancy is None:
            self.warped.show_image(draw_grid(warp_board(frame.image, self.points, size=480)))

    def _capture(self):
        if not self._discard_allowed() or self.source is None:
            return
        try:
            frame = self.source.latest()
            if frame is None:
                self.status.setText("Камера ещё не прислала кадр.")
                return
            self.stop_preview()
            self.photo = frame.image.copy()
            self._reset_editor()
            self._render()
        except (OSError, TimeoutError) as error:
            self.status.setText(str(error))
        self._refresh()

    def _load_photo(self, path):
        self.photo = read_image(path)
        self._reset_editor()
        self._render()
        self._refresh()

    def _open_photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Пустая доска", "", "Изображения (*.png *.jpg *.jpeg *.bmp)")
        if path and self._discard_allowed():
            try:
                self.stop_preview()
                self._load_photo(path)
            except (OSError, ValueError, cv2.error) as error:
                self.status.setText(str(error))

    def _load_corners(self, path):
        corners, size = load_calibration(Path(path))
        if self.photo is None or self.photo.shape[1::-1] != size:
            raise ValueError("Сначала откройте пустой кадр того же разрешения.")
        self._snapshot()
        self._orientation_needed = False
        self._active = 0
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

    def _analyze(self, operation, callback):
        if self._executor is None:
            try:
                callback(operation())
            except (ValueError, OSError, cv2.error) as error:
                self.status.setText(str(error))
        else:
            self._analysis = self._executor.submit(operation), callback
            self.status.setText("Обрабатываю снимок…")
            self._refresh()

    def _detect(self):
        photo = self.photo
        self._analyze(lambda: find_board_corners(photo), self._found)

    def _found(self, points):
        self._snapshot()
        self.points = list(map(tuple, points.tolist()))
        self._active = None
        self._orientation_needed = True
        self._render()
        self._refresh()

    def _reset_editor(self):
        self.points.clear()
        self._history.clear()
        self._orientation_needed = False
        self._active = None
        self._dragging = False

    def _snapshot(self):
        self._history.append((self.points.copy(), self._active, self._orientation_needed))
        del self._history[:-100]

    def _rotate(self):
        self._snapshot()
        self.points = self.points[1:] + self.points[:1]
        self._active = 0
        self._render()
        self._refresh()

    def _mirror(self):
        self._snapshot()
        self.points = self.points[:1] + self.points[:0:-1]
        self._active = 0
        self._render()
        self._refresh()

    def _reset_points(self):
        self._snapshot()
        self.points.clear()
        self._active = None
        self._orientation_needed = False
        self._render()
        self._refresh()

    def _add_corner(self, x, y):
        self._dragging = None
        if self.source is not None or self.photo is None:
            return
        scale = self.original.image_rect().width() / self.photo.shape[1]
        distances = [hypot(x - u, y - v) * scale for u, v in self.points]
        if distances and min(distances) <= 23:
            index = distances.index(min(distances))
            if self._orientation_needed:
                self._snapshot()
                self.points = self.points[index:] + self.points[:index]
                self._orientation_needed = False
                self._active = 0
            else:
                self._active = index
                self._dragging = False
        elif len(self.points) < 4:
            self._snapshot()
            self._active = len(self.points)
            self.points.append((x, y))
            self._dragging = True
        else:
            return
        self._render()
        self._refresh()

    def _drag_corner(self, x, y):
        if self.source is not None or self._active is None or self._dragging is None:
            return
        if not self._dragging:
            self._snapshot()
            self._dragging = True
        self.points[self._active] = (x, y)
        self._render()
        self._refresh()

    def _nudge_corner(self, dx, dy):
        if self.source is not None or self._active is None or self._orientation_needed:
            return
        x, y = self.points[self._active]
        height, width = self.photo.shape[:2]
        self._snapshot()
        self.points[self._active] = (min(width, max(0, x + dx)), min(height, max(0, y + dy)))
        self._render()
        self._refresh()

    def _undo_corner(self):
        if self.source is None and self._history:
            self.points, self._active, self._orientation_needed = self._history.pop()
            self._dragging = None
            self._render()
            self._refresh()

    def _grid(self):
        self._occupancy = None
        if self.source is not None:
            self.frame_id = -1
            self._preview()
        else:
            self._render()
        self._refresh()

    def _render(self):
        self._occupancy = None
        self.original.markers = tuple(self.points)
        self.original.active = self._active
        self.original.orientation_needed = self._orientation_needed
        self.original.show_image(self.photo)
        self.warped.show_image(None)
        if self.photo is None:
            self.info.clear()
            self.status.setText("Снимите пустую доску или откройте фото.")
            return
        h, w = self.photo.shape[:2]
        detail = f"{w} × {h}"
        if self._active is not None and not self._orientation_needed:
            x, y = self.points[self._active]
            detail += f"   ·   {CORNER_ORDER[self._active]}   {x:.1f}, {y:.1f} px"
        self.info.setText(detail)
        if len(self.points) < 4:
            self.status.setText(f"Укажите внешний угол {CORNER_ORDER[len(self.points)]} игрового поля "
                                f"({len(self.points) + 1}/4) или нажмите «Найти сетку».")
            return
        try:
            self.warped.show_image(draw_grid(warp_board(self.photo, self.points)))
        except (ValueError, cv2.error) as error:
            self.status.setText(str(error))
            return
        if self._orientation_needed:
            self.status.setText("Сетка найдена. Нажмите на метку у настоящего угла a1 на левом снимке. "
                                "Проверьте, где оказалась h1.")
        else:
            self.status.setText("Сверьте a1 и h1. Точки можно перетаскивать или сдвигать стрелками на 1 пиксель, "
                                "с Shift на 5. Правая кнопка отменяет правку.")

    def _save(self):
        try:
            if self._orientation_needed or self.source is not None:
                raise ValueError("Остановите просмотр и укажите угол a1")
            if self.photo is None:
                raise ValueError("Сначала загрузите снимок пустой доски")
            check_corners(self.points, self.photo.shape[1::-1])
            ok, png = cv2.imencode(".png", self.photo)
            if not ok:
                raise OSError("Не удалось сохранить снимок пустой доски")
            self.directory.mkdir(parents=True, exist_ok=True)
            folder = Path(mkdtemp(prefix="camera-", dir=self.directory))
            corners, empty_photo = folder / "board.json", folder / "empty.png"
            save_calibration(self.points, self.photo.shape[1::-1], corners)
            empty_photo.write_bytes(png.tobytes())
            self.settings = replace(self.settings, corners=str(corners), empty_photo=str(empty_photo),
                                    calibrated_index=self.index.value())
            self._remember_saved()
        except (OSError, ValueError, cv2.error) as error:
            self.status.setText(str(error))
            return
        saved = self.changed()
        self._refresh()
        note = " Ссылка не сохранена в профиле." if saved is False else ""
        self.status.setText(f"Калибровка и пустой кадр сохранены в {folder.name}." + note)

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
                image = read_image(path)
            if image.shape[:2] != self.photo.shape[:2]:
                raise ValueError("Снимок должен совпадать по разрешению с пустым кадром.")
            position = chess.Board(self._fen())
            if not position.is_valid():
                raise ValueError("Проверьте начальную позицию FEN на вкладке «Игра».")
            expected = frozenset(chess.square_name(s) for s in position.piece_map())
            args = (self.photo, image, tuple(self.points), self.settings, expected)
            if self.settings.options.get("fit_start", False):
                self._analyze(lambda: _analyze_position(*args), self._show_occupancy)
            else:
                self._show_occupancy(_analyze_position(*args))
        except (OSError, ValueError, cv2.error) as error:
            self.status.setText(str(error))

    def _show_occupancy(self, analysis):
        canvas, self._occupancy, self._expected, details = analysis
        self.warped.show_image(canvas)
        self.status.setText(details)
        self.info.setText("Нажмите клетку справа для оценки")
        self._refresh()

    def _inspect_square(self, x, y):
        if self._occupancy is None:
            return
        square = image_rc_to_square(int(y * 8 / self.warped.image.height()), int(x * 8 / self.warped.image.width()))
        occupied = self._occupancy.occupied[square]
        state = "занята" if occupied else "пуста"
        if occupied != (square in self._expected):
            state += " · отличается от FEN"
        self.info.setText(f"{square}   {state}   ·   {self._occupancy.confidence[square]:.0%}   "
                          f"·   оценка {self._occupancy.scores[square]:.1f}")

    def _options(self):
        dialog = VisionOptions(self.settings, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.settings = dialog.settings
            self.changed()
            if self._occupancy is not None:
                self._grid()


def _analyze_position(photo, image, points, settings, expected):
    """Use the game detector and the starting FEN to diagnose a single snapshot."""
    board = warp_board(image, points)
    reference = warp_board(photo, points)
    options = settings.options
    if options.get("align_frames", False):
        board = BoardAligner(reference).align(board)
    detector = OccupancyDetector(
        reference, threshold=options.get("occupancy_threshold", 8.0),
        offset=options.get("offset", (0.0, 0.0)),
        compensate_lighting=options.get("compensate_lighting", False),
        enhance_dark_contrast=options.get("enhance_dark_contrast", False),
    )
    fit = options.get("fit_start", False)
    match = detector.fit_to_position(reference, board, expected) if fit else None
    result = match[1] if match else detector.analyze(board)
    actual = {name for name, occupied in result.occupied.items() if occupied}
    unsure = {name for name, score in result.confidence.items() if score < settings.min_confidence}
    mismatch = actual ^ expected
    canvas = draw_occupancy(board, result)
    cell = canvas.shape[0] // 8
    for square in unsure | mismatch:
        row, col = square_to_image_rc(square)
        color = (42, 75, 235) if square in mismatch else (0, 187, 255)
        cv2.rectangle(canvas, (col * cell + 2, row * cell + 2),
                      ((col + 1) * cell - 3, (row + 1) * cell - 3), color, 4)
    notes = [f"Занятых клеток: {len(actual)}. Ниже порога уверенности: {len(unsure)} (жёлтый)."]
    if mismatch:
        notes.append(f"Отличий от FEN: {len(mismatch)} (красный).")
        for label, names in (("Не видно", expected - actual), ("Лишние", actual - expected)):
            if names:
                notes.append(label + " " + ", ".join(sorted(names)[:8]) + ("…" if len(names) > 8 else "."))
    else:
        notes.append("Занятые клетки совпали с FEN. Типы фигур камера не проверяет.")
    if fit and not match:
        notes.append("Зона по FEN не подобрана. Показаны исходные настройки.")
    if mismatch or unsure:
        high_empty = max(score for name, score in result.scores.items() if name not in expected)
        low_occupied = min(result.scores[name] for name in expected)
        midpoint = round((high_empty + low_occupied) / 2, 2)
        if high_empty < midpoint < low_occupied and 0.1 <= midpoint <= 254:
            notes.append(f"Если расстановка верна, попробуйте порог занятости {midpoint:g}.")
        else:
            notes.append("Одного порога недостаточно. Проверьте освещение, углы и расстановку.")
    return canvas, result, expected, " ".join(notes)
