"""Desktop window for teaching the SCARA board coordinates."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from math import degrees
from pathlib import Path
from queue import Empty, SimpleQueue
import sys

import chess
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QSlider, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from serial.tools import list_ports

from src.robot.arm import MovePiece, RemovePiece
from src.robot.scara_arm import ScaraArm
from src.robot.scara_calibrate import build_report, describe_point, print_checks, save_report
from src.controller.game_controller import GameState
from src.controller.workbench_game import WorkbenchGame
from src.robot.scara_config import BoardCalibration, CALIBRATION_SQUARES, PieceHeights, Point
from src.robot.scara_geometry import joint_angles
from src.robot.serial_transport import SerialTransport
from src.robot.workbench_controls import ArmSettings, GamePanel, HeightSettings, PIECE_NAMES, attach_button
from src.robot.workbench_settings import WorkbenchSettings
from src.vision.camera_panel import CameraPanel


PROJECT = Path(__file__).resolve().parents[2]
PROFILE_PATH = PROJECT / "config" / "workbench.local"
JOG_STEPS = (
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3,
    5, 7.5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250, 300,
)
QUICK_DISTANCES = (0.5, 5, 25)


def number_field(value, minimum, maximum, decimals, *, suffix=" мм"):
    field = QDoubleSpinBox()
    field.setDecimals(decimals)
    field.setRange(minimum, maximum)
    field.setValue(value)
    field.setSuffix(suffix)
    field.setKeyboardTracking(False)
    return field


class CalibrationWindow(QMainWindow):
    def __init__(self, config, *, profile=None, profile_path=None):
        super().__init__()
        self.setWindowTitle("SCARA · шахматный робот")
        self.resize(1060, 675)
        self.config = config
        profile = profile or WorkbenchSettings(arm=config)
        self.profile_path = profile_path
        self.map_path = profile.map_path
        self.calibration = None
        self.arm = None
        self.game = None
        self.game_closing = False
        self.trace_events = SimpleQueue()
        self.trial_events = SimpleQueue()
        self.anchors = {}
        self.report = None
        self.worker = ThreadPoolExecutor(max_workers=2)
        self.pending = None
        self.on_complete = None
        self.disconnecting = False
        self.closing = False

        content = QWidget()
        layout = QVBoxLayout(content)
        self.setCentralWidget(content)
        layout.addLayout(self._connection_controls())
        self.status = QLabel("Выберите USB-порт и подключите руку.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.sections = QTabWidget()
        arm_page = QWidget()
        columns = QHBoxLayout(arm_page)
        left = QVBoxLayout()
        left.addWidget(self._motion_controls())
        left.addWidget(self._anchor_controls())
        left.addStretch()
        columns.addLayout(left, 1)
        columns.addWidget(self._report_controls(), 2)
        self.sections.addTab(arm_page, "Рука и карта")
        self.sections.addTab(self._trial_controls(), "Пробный ход")
        self.camera = CameraPanel(profile.camera, PROJECT / "data", self._save_profile)
        self.sections.addTab(self.camera, "Камера")
        self.game_panel = GamePanel(profile.game, self._start_game, self._play_turn, self._finish_game)
        self.sections.addTab(self.game_panel, "Игра")
        self.sections.addTab(self._console_controls(), "Сериал")
        layout.addWidget(self.sections, 1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(25)
        self.game_timer = QTimer(self)
        self.game_timer.timeout.connect(self._automatic_turn)
        self.game_timer.start(400)
        self._refresh_ports()
        if self.map_path:
            self._read_map(Path(self.map_path), remember=False)
        self._refresh()

    def _connection_controls(self):
        row = QHBoxLayout()
        self.port = QComboBox()
        self.port.setEditable(True)
        self.port.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.port.setMinimumContentsLength(19)
        self.port.setAccessibleName("USB-порт")
        self.port.lineEdit().setPlaceholderText("USB-порт Arduino")
        self.scan = QPushButton("Найти порты")
        self.scan.clicked.connect(self._refresh_ports)
        self.settings = QPushButton("Рука и фигуры…")
        self.settings.clicked.connect(self._edit_settings)
        self.connect_button = QPushButton("Подключить")
        self.connect_button.clicked.connect(self._connect)
        row.addWidget(self.port, 1)
        row.addWidget(self.scan)
        row.addWidget(self.settings)
        self.height_settings = attach_button(row, "Высоты Z…", self._edit_heights)
        row.addWidget(self.connect_button)
        self.stop_button = attach_button(row, "Стоп / отключить", self._disconnect)
        return row

    def _motion_controls(self):
        group = QGroupBox("Ручной подвод")
        layout = QVBoxLayout(group)
        self.xyz = QLabel("X —     Y —     Z —")
        layout.addWidget(self.xyz)
        self.z_direction = QLabel()
        layout.addWidget(self.z_direction)
        self.joint_position = QLabel("Ветвь —     Плечо —     Локоть —")
        self.joint_position.setToolTip("Расчётные углы от вытянутого референса.")
        layout.addWidget(self.joint_position)
        fields = QGridLayout()
        fields.setColumnStretch(1, 1)
        self.step = number_field(1, JOG_STEPS[0], JOG_STEPS[-1], 3)
        self.step.setSingleStep(0.5)
        self.step.setAccessibleName("Шаг вдоль оси")
        self.step_slider = QSlider(Qt.Orientation.Horizontal)
        self.step_slider.setRange(0, len(JOG_STEPS) - 1)
        self.step_slider.setAccessibleName("Ползунок шага вдоль оси")
        self.step_slider.setValue(JOG_STEPS.index(1))
        self.step_slider.valueChanged.connect(self._select_step)
        self.step.valueChanged.connect(self._sync_step_slider)
        fields.addWidget(QLabel("Шаг"), 0, 0)
        fields.addWidget(self.step_slider, 0, 1)
        fields.addWidget(self.step, 0, 2)
        self.speed = number_field(self.config.speed, 5, 250, 1, suffix=" мм/с")
        self.speed.setSingleStep(5)
        self.speed.setAccessibleName("Скорость ручного подвода")
        fields.addWidget(QLabel("Скорость"), 1, 0)
        fields.addWidget(self.speed, 1, 2)
        self.jog_branch = QComboBox()
        self.jog_branch.addItem("Авто", None)
        self.jog_branch.addItem("B-1", -1)
        self.jog_branch.addItem("B1", 1)
        self.jog_branch.setAccessibleName("Ветвь локтя ручного подвода")
        self.jog_branch.setToolTip("Выбирайте другую ветвь в вытянутом референсе перед первым шагом.")
        fields.addWidget(QLabel("Ветвь локтя"), 2, 0)
        fields.addWidget(self.jog_branch, 2, 1, 1, 2)
        layout.addLayout(fields)

        jogs = QGridLayout()
        distances = (None, *QUICK_DISTANCES)
        labels = ["По шагу", *(f"{value:g} мм".replace(".", ",") for value in QUICK_DISTANCES)]
        for col, label in enumerate(labels, start=1):
            jogs.addWidget(QLabel(label), 0, col, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.moves = []
        self.quick_moves = {}
        for row, axis in enumerate("xyz", start=1):
            jogs.addWidget(QLabel(axis.upper()), row, 0)
            for col, (distance, label) in enumerate(zip(distances, labels), start=1):
                pair = QHBoxLayout()
                pair.setSpacing(2)
                for sign, symbol in ((-1, "−"), (1, "+")):
                    button = QPushButton(symbol)
                    button.setMinimumWidth(28)
                    description = f"{axis.upper()}{symbol} {label.lower()}"
                    button.setAccessibleName(description)
                    button.setToolTip(description)
                    button.clicked.connect(lambda checked=False, a=axis, s=sign, d=distance: self._jog(a, s, d))
                    pair.addWidget(button)
                    if distance is None:
                        self.moves.append(button)
                    else:
                        self.quick_moves[axis, sign, distance] = button
                jogs.addLayout(pair, row, col)
        layout.addLayout(jogs)
        self.reference_button = QPushButton("Подтвердить позу и включить")
        self.reference_button.clicked.connect(self._initialize)
        layout.addWidget(self.reference_button)
        return group

    def _select_step(self, index):
        self.step.setValue(JOG_STEPS[index])

    def _sync_step_slider(self, step):
        closest = min(range(len(JOG_STEPS)), key=lambda index: abs(JOG_STEPS[index] - step))
        with QSignalBlocker(self.step_slider):
            self.step_slider.setValue(closest)

    def _anchor_controls(self):
        group = QGroupBox("Центры опорных клеток")
        layout = QGridLayout(group)
        self.mark_buttons = {}
        self.mark_values = {}
        for row, cell in enumerate(CALIBRATION_SQUARES):
            button = QPushButton(f"Записать {cell}")
            button.clicked.connect(lambda checked=False, name=cell: self._mark(name))
            label = QLabel("—")
            self.mark_buttons[cell] = button
            self.mark_values[cell] = label
            layout.addWidget(button, row, 0)
            layout.addWidget(label, row, 1)
        return group

    def _report_controls(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("Клетка", "X, мм", "Y, мм", "Z указателя, мм"))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._refresh)
        self.tabs.addTab(self.table, "Карта доски")
        self.routes = QPlainTextEdit()
        self.routes.setReadOnly(True)
        self.tabs.addTab(self.routes, "Траектории")
        self.tabs.addTab(self._absolute_controls(), "XYZ и захват")
        layout.addWidget(self.tabs)
        actions = QHBoxLayout()
        self.load_button = attach_button(actions, "Открыть карту…", self._load_map)
        self.goto_button = attach_button(actions, "Над выбранной клеткой", self._goto_cell)
        self.check_button = QPushButton("Рассчитать и проверить")
        self.check_button.clicked.connect(self._calculate)
        self.save_button = QPushButton("Сохранить карту…")
        self.save_button.clicked.connect(self._save)
        actions.addStretch()
        actions.addWidget(self.check_button)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)
        return panel

    def _trial_controls(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        fields = QGridLayout()
        self.trial_source = QComboBox()
        self.trial_target = QComboBox()
        for field, initial in ((self.trial_source, "e2"), (self.trial_target, "e4")):
            for square in chess.SQUARES:
                field.addItem(chess.square_name(square), square)
            field.setCurrentText(initial)
        self.trial_piece = QComboBox()
        self.trial_occupant = QComboBox()
        self.trial_occupant.addItem("Пусто")
        for symbol, label in PIECE_NAMES.items():
            self.trial_piece.addItem(label, symbol)
            self.trial_occupant.addItem(label, symbol)
        self.trial_slot = QComboBox()
        self.trial_slot_label = QLabel("Слот снятия")
        self.trial_slot_label.setBuddy(self.trial_slot)
        for column, (label, field) in enumerate((
            ("Откуда", self.trial_source), ("Куда", self.trial_target), ("Фигура", self.trial_piece),
            ("На клетке назначения", self.trial_occupant),
        )):
            caption = QLabel(label)
            caption.setBuddy(field)
            fields.addWidget(caption, 0, column)
            fields.addWidget(field, 1, column)
        fields.addWidget(self.trial_slot_label, 0, 4)
        fields.addWidget(self.trial_slot, 1, 4)
        layout.addLayout(fields)

        self.trial_hint = QLabel()
        self.trial_hint.setWordWrap(True)
        layout.addWidget(self.trial_hint)
        self.trial_steps = QTableWidget(0, 4)
        self.trial_steps.setHorizontalHeaderLabels(("Этап", "Цель, мм / команда", "Ветвь", "Подтверждение"))
        header = self.trial_steps.horizontalHeader()
        for column in (0, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.trial_steps.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.trial_steps, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.trial_check = attach_button(buttons, "Проверить маршрут", self._check_trial)
        self.trial_run = attach_button(buttons, "Выполнить на руке…", self._run_trial)
        layout.addLayout(buttons)
        for field in (self.trial_source, self.trial_target, self.trial_piece, self.trial_occupant, self.trial_slot):
            field.currentIndexChanged.connect(self._trial_input_changed)
        self.speed.valueChanged.connect(self._trial_input_changed)
        return panel

    def _absolute_controls(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        row = QHBoxLayout()
        self.absolute = {}
        for axis in "xyz":
            spin = number_field(0, -9999, 9999, 3)
            spin.setAccessibleName(f"Цель {axis.upper()}")
            self.absolute[axis] = spin
            row.addWidget(QLabel(axis.upper()))
            row.addWidget(spin)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.copy_xyz = attach_button(row, "Взять текущую XYZ", self._copy_position)
        self.send_xyz = attach_button(row, "Перейти к XYZ", self._absolute_move)
        self.park = attach_button(row, "К референсу", self._park_arm)
        layout.addLayout(row)
        path_hint = QLabel("При смене X или Y рука идёт на высоте переноса, затем доводит Z до цели.")
        path_hint.setWordWrap(True)
        layout.addWidget(path_hint)
        row = QHBoxLayout()
        self.angles = {}
        self.gripper_buttons = []
        for close, key, label in ((False, "open_angle", "Открыть"), (True, "grip_angle", "Закрыть")):
            field = QSpinBox()
            field.setRange(-1, 180)
            field.setSpecialValueText("Из прошивки")
            value = getattr(self.config, key)
            field.setValue(-1 if value is None else value)
            field.setAccessibleName(f"Угол: {label.lower()}")
            field.valueChanged.connect(self._apply_angles)
            self.angles[key] = field
            row.addWidget(field)
            button = attach_button(row, label, lambda checked=False, close=close: self._try_gripper(close))
            self.gripper_buttons.append(button)
        layout.addLayout(row)
        self.servo_hint = QLabel("SG90 управляется углом. Усилие захвата не измеряется.")
        self.servo_hint.setWordWrap(True)
        layout.addWidget(self.servo_hint)
        row = QHBoxLayout()
        self.piece_type = QComboBox()
        for key, name in PIECE_NAMES.items():
            self.piece_type.addItem(name, key)
        row.addWidget(self.piece_type)
        self.record_pick = attach_button(row, "Записать Z захвата", lambda: self._record_piece_z("grip_z"))
        self.record_release = attach_button(row, "Записать Z отпускания", lambda: self._record_piece_z("release_z"))
        self.record_slot = attach_button(row, "Записать слот XY…", self._record_slot)
        layout.addLayout(row)
        self.piece_hint = QLabel()
        self.piece_type.currentIndexChanged.connect(self._show_piece_z)
        layout.addWidget(self.piece_hint)
        self._show_piece_z()
        self.settings_save = attach_button(layout, "Сохранить профиль", self._save_profile_button)
        layout.addStretch()
        return panel

    def _console_controls(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.serial_log = QPlainTextEdit()
        self.serial_log.setReadOnly(True)
        self.serial_log.document().setMaximumBlockCount(2000)
        layout.addWidget(self.serial_log, 1)
        row = QHBoxLayout()
        self.serial_input = QLineEdit()
        self.serial_input.setPlaceholderText("Например G1 X200 Y50 Z0 F10")
        self.serial_input.returnPressed.connect(self._send_serial)
        row.addWidget(self.serial_input, 1)
        self.serial_send = attach_button(row, "Отправить", self._send_serial)
        attach_button(row, "Очистить", self.serial_log.clear)
        layout.addLayout(row)
        return panel

    def _refresh_ports(self):
        current = self.port.currentText().strip()
        ports = sorted(list_ports.comports(), key=lambda port: (port.vid is None, port.device))
        names = [port.device for port in ports]
        self.port.clear()
        self.port.addItems(names)
        configured = self.config.port
        usb_names = [port.device for port in ports if port.vid is not None or "usb" in port.device.lower()]
        self.port.setCurrentText(
            current or (configured if configured in names or configured != "COM3" else "")
            or (usb_names[0] if usb_names else "")
        )

    def _refresh(self):
        idle = self.pending is None
        connected = self.arm is not None
        ready = connected and self.arm.ready and not self.arm.faulted and not self.disconnecting
        manual = idle and self.game is None
        setup = manual and not connected
        self.port.setEnabled(setup)
        self.scan.setEnabled(setup)
        self.settings.setEnabled(setup)
        self.height_settings.setEnabled(manual and not self.disconnecting)
        self.z_direction.setText("Z+ вверх · Z− вниз" if self.config.z_positive_up else "Z− вверх · Z+ вниз")
        self.connect_button.setEnabled(setup)
        self.reference_button.setVisible(connected and not self.arm.ready)
        self.reference_button.setEnabled(manual and connected and not self.arm.faulted)
        self.stop_button.setEnabled(connected and not self.disconnecting)
        for field in (self.step, self.step_slider, self.speed, self.copy_xyz, self.send_xyz, self.park,
                      self.record_pick, self.record_release, self.record_slot,
                      *self.absolute.values(), *self.moves, *self.quick_moves.values(),
                      *self.mark_buttons.values()):
            field.setEnabled(ready and manual)
        self.jog_branch.setEnabled(ready and manual and self.arm.transport.supports_scara_branch)
        if ready and idle:
            arm = self.arm
            _, elbow = joint_angles(arm.position.x, arm.position.y, arm.config.link1, arm.config.link2, arm.branch)
            self.joint_position.setText(
                f"B{arm.branch}     Плечо {degrees(arm.shoulder):+.1f}°     Локоть {degrees(elbow):+.1f}°"
            )
        elif not ready:
            self.joint_position.setText("Ветвь —     Плечо —     Локоть —")
        for button in self.gripper_buttons:
            button.setEnabled(manual and connected and not self.disconnecting and self.arm.gripper_ready)
        for field in self.angles.values():
            field.setEnabled(manual)
        self.piece_type.setEnabled(manual)
        self.xyz.setText(describe_point(self.arm.position) if ready else "X —     Y —     Z —")
        limits = self.arm.transport.servo_limits if connected else None
        self.servo_hint.setText(
            f"Углы из прошивки: закрытие {limits[0]}°, открытие {limits[1]}°. SG90 управляется углом."
            if limits else "SG90 управляется углом. Усилие захвата не измеряется."
        )
        self.check_button.setEnabled(manual and len(self.anchors) == len(CALIBRATION_SQUARES))
        self.save_button.setEnabled(manual and self.report is not None)
        self.load_button.setEnabled(manual)
        self.goto_button.setEnabled(manual and ready and self.report is not None and self.table.currentRow() >= 0)
        self.serial_input.setEnabled(manual and connected)
        self.serial_send.setEnabled(manual and connected)
        self.settings_save.setEnabled(manual and self.profile_path is not None)
        self.camera.set_locked(not manual)
        self.game_panel.refresh(self.game, idle and not self.game_closing)
        self._refresh_trial(manual, ready)

    def _refresh_trial(self, manual, ready):
        slots = tuple(name for name in self.config.slots if name not in self.config.reserve)
        if slots != tuple(self.trial_slot.itemText(i) for i in range(self.trial_slot.count())):
            selected = self.trial_slot.currentText()
            with QSignalBlocker(self.trial_slot):
                self.trial_slot.clear()
                self.trial_slot.addItems(slots)
                if selected in slots:
                    self.trial_slot.setCurrentText(selected)
            self.trial_steps.setRowCount(0)
        capture = self.trial_occupant.currentData() is not None
        self.trial_slot.setVisible(capture)
        self.trial_slot_label.setVisible(capture)
        for field in (self.trial_source, self.trial_target, self.trial_piece, self.trial_occupant, self.trial_slot):
            field.setEnabled(manual)
        can_run = manual and ready and self.calibration is not None and (not capture or bool(slots))
        self.trial_check.setEnabled(can_run)
        self.trial_run.setEnabled(can_run)
        if not ready:
            hint = "Подключите руку по USB и подтвердите исходную позу."
        elif self.calibration is None:
            hint = "Откройте или рассчитайте карту руки на вкладке «Рука и карта»."
        elif capture and not slots:
            hint = "Для снятия фигуры задайте свободный слот в «Рука и фигуры…» или запишите его по XYZ."
        else:
            hint = f"Скорость {self.speed.value():g} мм/с из «Ручного подвода». Начало из текущей позы."
        self.trial_hint.setText(hint)

    def _trial_input_changed(self):
        self.trial_steps.setRowCount(0)
        self._refresh()

    def _trial_request(self):
        source, target = self.trial_source.currentData(), self.trial_target.currentData()
        if source == target:
            raise ValueError("Выберите разные начальную и целевую клетки.")
        board = chess.Board(None)
        board.set_piece_at(source, chess.Piece.from_symbol(self.trial_piece.currentData().upper()))
        actions = []
        occupant = self.trial_occupant.currentData()
        if occupant is not None:
            slot = self.trial_slot.currentText()
            if not slot:
                raise ValueError("Выберите свободный слот для снятой фигуры.")
            board.set_piece_at(target, chess.Piece.from_symbol(occupant))
            actions.append(RemovePiece(target, slot))
        actions.append(MovePiece(source, target))
        return board, tuple(actions), self.calibration

    def _check_trial(self):
        self.trial_steps.setRowCount(0)
        if self.arm is None:
            return None
        try:
            request = self._trial_request()
            speed = self.speed.value()
            commands = self.arm.plan_trial(*request, speed=speed)
        except (ValueError, KeyError, RuntimeError) as error:
            self.status.setText(f"Пробный ход отклонён. {error}")
            return None
        self.trial_steps.setRowCount(len(commands))
        for row, command in enumerate(commands):
            target = describe_point(command.position) if command.position is not None else command.wire
            branch = f"B{command.branch}" if command.branch is not None else ""
            for col, value in enumerate((command.stage, target, branch, "")):
                self.trial_steps.setItem(row, col, QTableWidgetItem(value))
        self.status.setText("Маршрут рассчитан. Готов к проверке на руке.")
        return request, speed

    def _run_trial(self):
        arm = self.arm
        plan = self._check_trial()
        if plan is None:
            return
        request, speed = plan
        _, actions, _ = request
        move = actions[-1]
        start, end = chess.square_name(move.source), chess.square_name(move.target)
        target_instruction = (
            f"Поставьте выбранную снимаемую фигуру на {end} и освободите слот «{actions[0].slot}»."
            if len(actions) > 1 else f"Освободите {end}."
        )
        answer = QMessageBox.question(
            self, "Выполнить пробный ход по USB?",
            f"Поставьте фигуру «{self.trial_piece.currentText()}» на {start}. {target_instruction}\n"
            f"Уберите остальные фигуры с доски. Рука выполнит {start} → {end} на скорости {speed:g} мм/с.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Ok or self.arm is not arm or self.pending is not None:
            return
        row = 0

        def confirmed(_):
            nonlocal row
            self.trial_events.put(row)
            row += 1

        self.status.setText(f"Пробный ход {start} → {end} выполняется…")
        self._submit(lambda: arm.execute_trial(*request, speed=speed, on_command=confirmed),
                     lambda _: self.status.setText("Arduino подтвердила все этапы. Проверьте положение фигуры."))

    def _update_trial_steps(self):
        while True:
            try:
                row = self.trial_events.get_nowait()
            except Empty:
                break
            item = self.trial_steps.item(row, 3)
            if item is not None:
                item.setText("Подтверждён")
                self.trial_steps.scrollToItem(item)

    def _edit_settings(self):
        dialog = ArmSettings(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.config != self.config:
            links_changed = (dialog.config.link1, dialog.config.link2) != (self.config.link1, self.config.link2)
            self.config = dialog.config
            if links_changed:
                self._clear_marks()
                self.map_path = ""
            elif self.calibration is not None:
                self._show_report(self.calibration)
            self.status.setText("Рабочая область обновлена.")
            self._show_piece_z()
            self._save_profile()
            self._refresh()

    def _edit_heights(self):
        arm = self.arm
        current_z = arm.position.z if arm is not None and arm.ready else None
        dialog = HeightSettings(self.config, self, current_z)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.config == self.config:
            return
        if self.arm is arm and self.pending is None:
            self._apply_heights(dialog.config, "Высоты Z обновлены.")

    def _apply_heights(self, settings, message):
        if self.arm is not None:
            self.arm.config = replace(
                self.arm.config, min_z=settings.min_z, max_z=settings.max_z, z_positive_up=settings.z_positive_up,
                travel_z=settings.travel_z, grip_z=settings.grip_z, release_z=settings.release_z,
                piece_heights=settings.piece_heights, clearance=settings.clearance,
            )
        self.config = settings
        if self.calibration is not None:
            self._show_report(self.calibration, select_tab=False)
        self._show_piece_z()
        self.status.setText(message)
        self._save_profile()
        self._refresh()

    def _save_profile(self):
        if self.profile_path is None:
            return False
        try:
            profile = WorkbenchSettings(self.config, self.map_path, self.camera.settings, self.game_panel.settings())
            profile.save(self.profile_path, backup=True)
        except (OSError, ValueError) as error:
            self.status.setText(f"Не удалось сохранить настройки: {error}")
            return False
        return True

    def _save_profile_button(self):
        if self._save_profile():
            self.status.setText("Рабочий профиль сохранён.")

    def _submit(self, operation, on_complete):
        self.pending = self.worker.submit(operation)
        self.on_complete = on_complete
        self._refresh()

    def _poll(self):
        if self.arm is not None and self.pending is None:
            try:
                self.arm.transport.poll_idle()
            except OSError as error:
                self._disconnect(reason=f"Ошибка связи: {error}.")
        for _ in range(128):
            try:
                direction, line = self.trace_events.get_nowait()
            except Empty:
                break
            self.serial_log.appendPlainText(f"{direction}  {line}")
        completed = self.pending is not None and self.pending.done()
        self._update_trial_steps()
        if not completed:
            return
        future, complete = self.pending, self.on_complete
        self.pending = self.on_complete = None
        try:
            result = future.result()
        except Exception as error:
            if self.disconnecting:
                self._disconnected(None)
            elif self.arm is not None and self.arm.faulted:
                self._disconnect(reason=f"Ошибка связи: {error}.")
            else:
                self.status.setText(f"Ошибка: {error}")
        else:
            complete(result)
        self._refresh()
        if self.game_closing and self.game is not None and self.pending is None:
            self._finish_game()
        if self.closing and self.pending is None:
            self.close()

    def _connect(self):
        port = self.port.currentText().strip()
        if not port:
            self.status.setText("Выберите или введите USB-порт Arduino.")
            return
        config = replace(self.config, port=port)
        confirmed = QMessageBox.question(
            self, "Подключить Arduino",
            "Закройте Serial Monitor, освободите доску и обеспечьте опору Z. "
            f"Проверьте, что диапазон Z от {config.lower_z:g} до {config.upper_z:g} мм подходит установке.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirmed != QMessageBox.StandardButton.Ok:
            return

        def connect_arm():
            def trace(direction, line):
                self.trace_events.put((direction, line))

            transport = SerialTransport.open(config, write_timeout=min(1, config.timeout), trace=trace)
            arm = ScaraArm(chess.Board(None), config, transport)
            try:
                transport.command("M18")
            except BaseException:
                arm.close()
                raise
            return arm

        self.status.setText("Подключение…")
        self._submit(connect_arm, self._connected)

    def _connected(self, arm):
        self.arm = arm
        self.jog_branch.setCurrentIndex(0)
        if self.calibration is None:
            self._clear_marks()
        self.config = replace(self.config, port=arm.config.port)
        self._save_profile()
        self.status.setText(f"Выставьте руку вручную в референс ({describe_point(arm.config.reference)} мм), "
                            "затем подтвердите позу.")

    def _initialize(self):
        arm = self.arm
        self.status.setText("Установка референса…")
        self._submit(lambda: arm.initialize(reference_confirmed=True), self._motion_ready)

    def _motion_ready(self, _):
        self.status.setText("Рука готова. Первый шаг из вытянутой позы — X− в колонке «0,5 мм».")

    def _jog(self, axis, sign, distance=None):
        arm = self.arm
        distance = self.step.value() if distance is None else distance
        target = replace(arm.position, **{axis: getattr(arm.position, axis) + sign * distance})
        speed, branch = self.speed.value(), self.jog_branch.currentData()
        self.status.setText(f"Перемещение к {describe_point(target)} мм…")
        self._submit(lambda: arm.jog(target, speed=speed, branch=branch),
                     lambda _: self.status.setText("Перемещение подтверждено."))

    def _copy_position(self):
        for axis, field in self.absolute.items():
            field.setValue(getattr(self.arm.position, axis))

    def _absolute_move(self):
        arm, speed = self.arm, self.speed.value()
        target = Point(**{name: field.value() for name, field in self.absolute.items()})
        self.status.setText(f"Абсолютное перемещение к {describe_point(target)} мм…")
        self._submit(lambda: arm.move_to(target, speed=speed),
                     lambda _: self.status.setText("Абсолютное перемещение подтверждено."))

    def _park_arm(self):
        arm, speed = self.arm, self.speed.value()

        self._submit(lambda: arm.move_to(arm.config.reference, speed=speed),
                     lambda _: self.status.setText("Рука в исходной точке."))

    def _apply_angles(self):
        angles = {key: None if field.value() == -1 else field.value() for key, field in self.angles.items()}
        try:
            self.config = replace(self.config, **angles)
        except ValueError as error:
            self.status.setText(str(error))
            return
        if self.arm is not None:
            self.arm.config = replace(self.arm.config, **angles)
        self._save_profile()

    def _show_piece_z(self):
        symbol = self.piece_type.currentData()
        pick, drop = self.config.piece_z(chess.Piece.from_symbol(symbol))
        self.piece_hint.setText(f"{PIECE_NAMES[symbol]} · захват Z={pick:g} мм · отпускание Z={drop:g} мм")

    def _record_piece_z(self, field):
        symbol = self.piece_type.currentData()
        z = self.arm.position.z
        profile = self.config.piece_heights.get(symbol, PieceHeights())
        if profile.grip_z is None and profile.release_z is None:
            profile = replace(profile, grip_z=z, release_z=z)
        try:
            settings = replace(self.config, piece_heights=self.config.piece_heights | {
                symbol: replace(profile, **{field: z}),
            })
        except ValueError as error:
            self.status.setText(str(error))
            return
        self._apply_heights(settings, f"Z фигуры «{PIECE_NAMES[symbol]}» записана.")

    def _record_slot(self):
        name, ok = QInputDialog.getText(self, "Записать слот", "Имя слота")
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self.config.slots and QMessageBox.question(
            self, "Обновить слот", f"Обновить XY слота «{name}»?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        position = self.arm.position
        slots = self.config.slots | {name: (position.x, position.y)}
        try:
            self.config = replace(self.config, slots=slots)
            self.arm.config = replace(self.arm.config, slots=slots)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self._save_profile()
        self.status.setText(f"Слот «{name}» записан.")

    def _try_gripper(self, close):
        arm = self.arm
        field = self.angles["grip_angle" if close else "open_angle"]
        angle = None if field.value() == -1 else field.value()
        self._submit(lambda: arm.set_gripper(close=close, angle=angle),
                     lambda _: self.status.setText("Arduino подтвердила команду захвата."))

    def _send_serial(self):
        if self.pending is not None or self.arm is None or self.game is not None:
            return
        line = self.serial_input.text().strip().upper()
        if not line:
            return
        arm = self.arm
        default_speed = self.speed.value()
        if line in ("OFF", "M18"):
            self.serial_input.clear()
            self._disconnect()
            return

        def send():
            command, *args = line.split()
            if command in ("G0", "G1"):
                values = {}
                for arg in args:
                    axis = arg[0]
                    if axis not in "XYZF" or axis.lower() in values:
                        raise ValueError("Используйте координаты X Y Z и скорость F")
                    values[axis.lower()] = float(arg[1:])
                speed = values.pop("f", default_speed)
                arm.jog(replace(arm.position, **values), speed=speed)
            elif command in ("M3", "M5"):
                if len(args) > 1 or args and not args[0].startswith("T"):
                    raise ValueError("Укажите угол в формате M3 T70 или M5 T90")
                angle = int(args[0][1:]) if args else None
                arm.set_gripper(close=command == "M3", angle=angle)
            elif line == "M115":
                arm.transport.probe()
            elif line == "M400":
                arm.transport.barrier()
            elif line == "M114":
                if not arm.transport.supports_scara_branch:
                    raise ValueError("Команда M114 доступна после обновления прошивки.")
                arm.transport.command(line)
            elif command in ("M106", "M107", "G4"):
                arm.transport.command(line)
            else:
                raise ValueError("Доступны G0/G1, G4, M3/M5, M106/M107, M114/M115, M400 и M18. Референс задаётся в окне.")

        self.serial_input.clear()
        self._submit(send, lambda _: self.status.setText("Команда подтверждена."))

    def _disconnect(self, checked=False, *, reason=""):
        if self.arm is None or self.disconnecting:
            return
        arm, previous, game = self.arm, self.pending, self.game
        self.disconnecting = True
        self.status.setText(f"{reason} Остановка и отключение приводов…".strip())

        def stop():
            session = game
            try:
                if session is not None:
                    session.request_stop()
                arm.transport.stop()
            finally:
                if previous is not None:
                    wait((previous,))
                    if session is None and not previous.cancelled() and previous.exception() is None:
                        result = previous.result()
                        if isinstance(result, WorkbenchGame):
                            session = result
                try:
                    arm.close()
                finally:
                    if session is not None:
                        session.close()

        self._submit(stop, lambda _: self._disconnected(reason))

    def _disconnected(self, reason):
        self.arm = None
        self.game = None
        self.game_closing = False
        self.disconnecting = False
        message = "Сессия завершена. При следующем подключении заново выставьте референс."
        self.status.setText(f"{reason} {message}".strip() if reason is not None else
                            "Не удалось подтвердить отключение. Проверьте руку перед новым подключением.")

    def _clear_report(self):
        self.report = None
        self.calibration = None
        self.table.setRowCount(0)
        self.routes.clear()
        self.trial_steps.setRowCount(0)

    def _clear_marks(self):
        self.anchors.clear()
        for label in self.mark_values.values():
            label.setText("—")
        self._clear_report()

    def _mark(self, cell):
        self.anchors[cell] = self.arm.position
        self.mark_values[cell].setText(describe_point(self.arm.position))
        self._clear_report()
        self._refresh()
        self.status.setText(f"Точка {cell} записана.")

    def _calculate(self):
        try:
            self._show_report(BoardCalibration(**self.anchors))
        except ValueError as error:
            self.status.setText(f"Ошибка калибровки: {error}")
            return
        self.status.setText("Карта рассчитана. Геометрические результаты доступны на вкладке «Траектории».")
        self._refresh()

    def _show_report(self, calibration, *, select_tab=True):
        self.report = build_report(calibration, self.config)
        self.calibration = calibration
        self.trial_steps.setRowCount(0)
        cells = self.report["cells"]
        self.table.setRowCount(len(cells))
        for row, (name, point) in enumerate(cells.items()):
            for col, value in enumerate((name, *(f"{point[axis]:.3f}" for axis in "xyz"))):
                self.table.setItem(row, col, QTableWidgetItem(value))
        summary = []
        print_checks(self.report, summary.append, issue_limit=None)
        self.routes.setPlainText("\n".join(summary))
        if select_tab:
            self.tabs.setCurrentWidget(self.routes if self.report["checks"]["issues"] else self.table)

    def _read_map(self, path, *, remember=True):
        try:
            calibration = BoardCalibration.from_file(path, for_hardware=True, config=self.config)
            self._show_report(calibration)
        except (OSError, ValueError) as error:
            self.status.setText(f"Не удалось открыть карту: {error}")
            return
        self.map_path = str(path)
        self.anchors = {cell: getattr(calibration, cell) for cell in CALIBRATION_SQUARES}
        for cell, point in self.anchors.items():
            self.mark_values[cell].setText(describe_point(point))
        self.status.setText(f"Открыта карта «{path.name}».")
        if remember:
            self._save_profile()
        self._refresh()

    def _load_map(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть карту руки", self.map_path or str(PROJECT / "data"),
                                              "JSON (*.json)")
        if path:
            self._read_map(Path(path))

    def _goto_cell(self):
        row = self.table.currentRow()
        if row < 0:
            return
        cell = self.table.item(row, 0).text()
        target = Point(**self.report["cells"][cell])
        arm, speed = self.arm, self.speed.value()
        self._submit(lambda: arm.move_above(target, speed=speed),
                     lambda _: self.status.setText(f"Захват над {cell} на высоте переноса."))

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить карту", str(PROJECT / "data" / "scara-board.json"), "JSON (*.json)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        output = Path(path)
        if not output.suffix:
            output = output.with_suffix(".json")
        try:
            save_report(self.report | {"source": "usb"}, output)
        except FileExistsError:
            self.status.setText("Такой файл уже существует. Выберите другое имя.")
        except OSError as error:
            self.status.setText(f"Не удалось сохранить карту: {error}")
        else:
            self.map_path = str(output)
            self._save_profile()
            self.status.setText(f"Карта сохранена: {output}")

    def _start_game(self):
        arm = self.arm
        try:
            settings = self.game_panel.settings()
            if settings.mode == "robot":
                if arm is None or not arm.ready:
                    raise ValueError("Подключите реальную руку и подтвердите исходную позу")
                if self.calibration is None:
                    raise ValueError("Откройте или рассчитайте карту реальной руки")
                arm.config = replace(arm.config, board_calibration=self.calibration)
            self.camera.stop_preview()
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self._save_profile()
        self.status.setText("Подготовка партии…")
        self._submit(lambda: WorkbenchGame(settings, self.camera.settings, arm), self._game_started)

    def _game_started(self, game):
        self.game = game
        self.game_panel.render(game, GameState.WAIT_HUMAN)
        self.status.setText("Партия начата.")
        if game.controller is None and game.game.turn == game.settings.robot_color and not self.closing:
            self._play_turn(None)

    def _play_turn(self, move):
        game = self.game
        if game is None or self.pending is not None or self.game_closing:
            return
        if game.controller is None and not move and game.game.turn != game.settings.robot_color:
            self.status.setText("Выберите фигуру и клетку на доске или введите ход.")
            return
        self.status.setText("Обработка хода…")
        self._submit(lambda: game.advance(move), self._game_advanced)

    def _automatic_turn(self):
        game = self.game
        if self.closing or self.game_closing or self.pending is not None or game is None or game.controller is None:
            return
        if self.game_panel.auto.isChecked() and not self.game_panel.candidates.isVisibleTo(self.game_panel):
            if game.controller.state not in (GameState.ERROR, GameState.FINISHED):
                self._play_turn(None)

    def _game_advanced(self, state):
        self.game_panel.render(self.game, state)
        status = {GameState.FINISHED: "Партия завершена.", GameState.ERROR: "Партия остановлена. Ошибка на вкладке «Игра»."}
        self.status.setText(status.get(state, "Действие завершено. Подробности на вкладке «Игра»."))

    def _finish_game(self):
        if self.game is None:
            return
        if self.pending is not None:
            self.game_closing = True
            if self.game.settings.mode == "robot":
                self._disconnect()
            else:
                self.game.request_stop()
            return
        game = self.game
        self.game = None
        self.game_closing = False
        self._submit(game.close, lambda _: self.status.setText("Партия закрыта."))

    def closeEvent(self, event):
        if self.arm is not None or self.pending is not None or self.game is not None:
            self.closing = True
            event.ignore()
            if self.arm is not None:
                self._disconnect()
            else:
                self._finish_game()
            return
        self.camera._stop_with_status()
        self.timer.stop()
        self.game_timer.stop()
        self.worker.shutdown(wait=False)
        super().closeEvent(event)


def main():
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Калибровка SCARA")
    profile_path = PROFILE_PATH
    try:
        profile = WorkbenchSettings.load(PROJECT, PROFILE_PATH)
    except (OSError, ValueError, TypeError, KeyError) as error:
        QMessageBox.warning(None, "Настройки SCARA", f"Ошибка чтения профиля: {error}\n"
                            "Автосохранение выключено. Исходный профиль оставлен без изменений.")
        profile = WorkbenchSettings()
        profile_path = None
    window = CalibrationWindow(profile.arm, profile=profile, profile_path=profile_path)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
