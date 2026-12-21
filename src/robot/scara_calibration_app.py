"""Desktop window for teaching the SCARA board coordinates."""

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime
from math import degrees, hypot, isfinite
from threading import Event
from pathlib import Path
from queue import Empty, SimpleQueue
import sys

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QDialog, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
try:
    import chess
    import cv2
    import numpy
    import tomllib
    from serial import Serial
    from serial.tools import list_ports
except (ImportError, OSError) as startup_error:
    if __name__ != "__main__":
        raise
    startup_app = QApplication([sys.argv[0]])
    QMessageBox.critical(None, "Зависимости SCARA",
                         "Нужны Python 3.11 или новее и зависимости из requirements-calibration.txt. "
                         "Запустите SCARA Setup для своей системы.\n\n" + str(startup_error))
    sys.exit(1)

from src.robot.arm import MovePiece, RemovePiece
from src.robot.joint_view import JointView
from src.robot.profile_menu import ProfileMenu
from src.robot.scara_arm import ScaraArm
from src.robot.scara_calibrate import build_report, describe_point, print_checks, save_report
from src.controller.game_controller import GameState
from src.controller.workbench_game import WorkbenchGame
from src.robot.scara_config import BoardCalibration, CALIBRATION_SQUARES, PieceHeights, Point
from src.robot.scara_geometry import joint_angles
from src.robot.serial_transport import JointSearchError, SerialTransport
from src.robot.workbench_controls import ArmSettings, GamePanel, PIECE_NAMES, attach_button
from src.robot.workbench_settings import WorkbenchSettings, top_zero
from src.robot.workbench_ui import BoardView, HistoryLine, apply_theme, set_badge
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


class MotorControls(QWidget):
    """Same single-click motor control before training and on the board."""
    def __init__(self, move):
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(4, 4, 4, 4)
        self.amount = QSpinBox()
        self.amount.setRange(1, 16)
        self.amount.setAccessibleName("Микрошагов за нажатие")
        grid.addWidget(QLabel("Микрошагов за нажатие"), 0, 0, 1, 3)
        grid.addWidget(self.amount, 0, 3)
        self.buttons, self.counts = {}, {}
        for row, (axis, name) in enumerate((("X", "локоть"), ("Y", "плечо"), ("Z", "высота")), 1):
            grid.addWidget(QLabel(f"{axis} · {name}"), row, 0)
            for column, (sign, symbol) in enumerate(((-1, "−"), (1, "+")), 1):
                button = QPushButton(symbol)
                button.setAutoDefault(False)
                button.setAccessibleName(f"Мотор {axis} {symbol}")
                button.setProperty("role", "jog")
                button.clicked.connect(lambda checked=False, a=axis, d=sign: move(self, a, d))
                self.buttons[axis, sign] = button
                grid.addWidget(button, row, column)
            self.counts[axis] = QLabel("0")
            self.counts[axis].setToolTip("Сумма микрошагов с начала подстройки")
            grid.addWidget(self.counts[axis], row, 3, alignment=Qt.AlignmentFlag.AlignCenter)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        grid.addWidget(self.hint, 4, 0, 1, 4)
        grid.setRowStretch(5, 1)

    def refresh(self, arm, enabled, levels):
        self.setEnabled(enabled)
        for axis, label in self.counts.items():
            n = arm.motor_steps[axis] if arm else 0
            label.setText(f"{n:+d}" if n else "0")
        if not arm:
            text = "Подключите Mega"
        elif not getattr(arm.transport, "motor_trim", False):
            text = "Обновите прошивку Mega"
        elif levels and arm.trim_origin is not None:
            text = "Датчики  " + "   ·   ".join(f"{a}− {levels[a]}" for a in "XYZ")
        else:
            text = "Мотор Y также влияет на угол локтя."
        self.hint.setText(text)


class CalibrationWindow(QMainWindow):
    def __init__(self, config, *, profile=None, profile_path=None):
        super().__init__()
        self.setWindowTitle("SCARA · шахматный робот")
        apply_theme(self)
        available = self.screen().availableGeometry()
        self.resize(min(1200, available.width() - 24), min(825, available.height() - 56))
        self.config = top_zero(config)
        profile = profile or WorkbenchSettings(arm=config)
        self.profile_path = profile_path
        self._profile_file = profile_path
        self._profile_bytes = self._read_profile_bytes()
        self.shoulder_edges = profile.shoulder_edges
        self.elbow_edges = profile.elbow_edges
        self.map_path = self._saved_map_path = profile.map_path
        self.calibration = None
        self.arm = None
        self.game = None
        self.game_closing = False
        self.trace_events = SimpleQueue()
        self.trial_events = SimpleQueue()
        self.anchors = {}
        self._teach_cell = None
        self.report = None
        self.worker = ThreadPoolExecutor(max_workers=2)
        self.pending = None
        self.on_complete = None
        self.disconnecting = False
        self.closing = False
        self.connect_cancel = None
        self._mark_history = []
        self._map_dirty = False
        self._profile_error = ""
        self._last_trial_pose = None

        content = QWidget()
        content.setObjectName("shell")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(15, 10, 15, 12)
        layout.setSpacing(7)
        header = QHBoxLayout()
        brand = QLabel("SCARA")
        brand.setObjectName("brand")
        header.addWidget(brand)
        self.connection_badge, self.reference_badge, self.map_badge = QLabel(), QLabel(), QLabel()
        for badge in (self.connection_badge, self.reference_badge, self.map_badge):
            header.addWidget(badge)
        header.addStretch()
        self.activity = QProgressBar()
        self.activity.setRange(0, 0)
        self.activity.setTextVisible(False)
        self.activity.setFixedSize(100, 5)
        header.addWidget(self.activity)
        self.profile_hint = QLabel()
        self.profile_hint.setObjectName("muted")
        self.profile_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.profile_hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.profile_hint, 3)
        layout.addLayout(header)
        self.setCentralWidget(content)
        layout.addLayout(self._connection_controls())
        self.status = QLabel("Выберите USB-порт и подключите руку.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.status)

        self.sections = QTabWidget()
        self.sections.setObjectName("pages")
        self.sections.tabBar().setDrawBase(False)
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
        self.camera = CameraPanel(profile.camera, PROJECT / "data", self._save_profile, executor=self.worker,
                                  fen=lambda: self.game_panel.fen.text().strip() or chess.STARTING_FEN)
        self.sections.addTab(self.camera, "Камера")
        self.game_panel = GamePanel(profile.game, self._start_game, self._play_turn, self._finish_game)
        self.game_panel.status_changed.connect(self.status.setText)
        self.sections.addTab(self.game_panel, "Игра")
        self.sections.addTab(self._console_controls(), "Сериал")
        self.settings_page = QWidget()
        self.settings_layout = QVBoxLayout(self.settings_page)
        self._reset_settings()
        self.sections.addTab(self.settings_page, "Настройки")
        self.profile_menu = ProfileMenu(self)
        header.addWidget(self.profile_menu)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.sections)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        layout.addWidget(scroll, 1)
        self.step.setValue(profile.step_mm)
        self.step.editingFinished.connect(self._save_profile)
        self.step_slider.sliderReleased.connect(self._save_profile)
        self.stop_shortcut = QShortcut(QKeySequence("Esc"), self)
        self.stop_shortcut.setAutoRepeat(False)
        self.stop_shortcut.activated.connect(self.stop_button.click)
        self.speed.setValue(profile.jog_speed or self.config.speed)
        self.sections.currentChanged.connect(self._refresh)
        self.tabs.currentChanged.connect(self._map_tab_changed)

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
        self.port.setMinimumContentsLength(12)
        self.port.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.port.setAccessibleName("USB-порт")
        self.port.lineEdit().setPlaceholderText("USB-порт Arduino")
        self.scan = QPushButton("Найти порты")
        self.scan.clicked.connect(self._refresh_ports)
        self.connect_button = QPushButton("Подключить")
        self.connect_button.clicked.connect(self._connect)
        self.connect_button.setProperty("role", "primary")
        row.addWidget(self.port, 1)
        row.addWidget(self.scan)
        row.addWidget(self.connect_button)
        self.stop_button = attach_button(row, "Стоп  ·  Esc", self._disconnect)
        self.stop_button.setProperty("role", "stop")
        self.stop_button.setToolTip("Остановить и снять удержание всех осей. Обеспечьте опору Z.")
        return row

    def _motion_controls(self):
        group = QGroupBox("Ручной подвод")
        layout = QVBoxLayout(group)
        self.xyz = QLabel("X —     Y —     Z —")
        self.xyz.setObjectName("readout")
        self.xyz.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.xyz)
        self.z_direction = QLabel()
        self.z_direction.setObjectName("muted")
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
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(5, 250)
        self.speed_slider.setValue(round(self.speed.value()))
        self.speed_slider.setAccessibleName("Скорость, мм/с")
        self.speed_slider.valueChanged.connect(self.speed.setValue)
        self.speed.valueChanged.connect(self._speed_changed)
        self.speed.setToolTip("Скорость подвода и пробного хода. Скорость партии задаётся в «Настройках».")
        self.speed.editingFinished.connect(self._save_profile)
        self.speed_slider.sliderReleased.connect(self._save_profile)
        fields.addWidget(self.speed_slider, 1, 1)
        fields.addWidget(self.speed, 1, 2)
        self.jog_branch = QComboBox()
        self.jog_branch.addItem("Авто", None)
        self.jog_branch.addItem("B-1", -1)
        self.jog_branch.addItem("B1", 1)
        self.jog_branch.setAccessibleName("Ветвь локтя ручного подвода")
        self.jog_branch.setToolTip("Выбирайте другую ветвь в вытянутом референсе перед первым шагом.")
        fields.addWidget(QLabel("Ветвь локтя"), 2, 0)
        fields.addWidget(self.jog_branch, 2, 1, 1, 2)
        cartesian = QWidget()
        coordinates = QVBoxLayout(cartesian)
        coordinates.setContentsMargins(0, 0, 0, 0)
        coordinates.addLayout(fields)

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
                    button.setMinimumWidth(29)
                    button.setProperty("role", "step" if distance is None else "jog")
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
        coordinates.addLayout(jogs)
        self.jog_modes = QTabWidget()
        self.jog_modes.addTab(cartesian, "XYZ · мм")
        self.board_motors = MotorControls(self._trim_motor)
        self.jog_modes.addTab(self.board_motors, "Моторы · микрошаги")
        layout.addWidget(self.jog_modes)
        self.home_all = attach_button(layout, "Найти референс всех осей…", lambda: self._joint_home(True))
        self.home_all.setProperty("role", "primary")
        self.home_more = attach_button(layout, "Другие варианты и обучение…", self._open_home_options)
        self.rehome = attach_button(layout, "Повторить поиск референса…", self._rehome)

        self.home_dialog = QDialog(self)
        self.home_dialog.setWindowTitle("Референс и обучение")
        self.home_dialog.setMinimumWidth(420)
        options = QVBoxLayout(self.home_dialog)
        options.setSpacing(10)
        modes = QVBoxLayout()
        group_modes = QGroupBox("Другие способы")
        group_modes.setLayout(modes)
        options.addWidget(group_modes)
        self.home_pair = attach_button(modes, "Локоть и плечо · Z вручную…", lambda: self._joint_home(False))
        self.center_shoulder = attach_button(modes, "Только плечо · центр флажка…",
                                             lambda: self._optical_home(False, center=True))
        self.home_shoulder = attach_button(modes, "Только плечо · обученный ноль…", lambda: self._optical_home(False))
        manual_hint = QLabel("Для ручного запуска выпрямите руку в нулевой позе и выставьте верхний ноль Z.")
        manual_hint.setWordWrap(True)
        modes.addWidget(manual_hint)
        self.reference_button = attach_button(modes, "Подтвердить ручную позу и включить", self._initialize)
        fine = QGroupBox("Точная подстройка перед обучением")
        self.training_motors = MotorControls(self._trim_motor)
        QVBoxLayout(fine).addWidget(self.training_motors)
        options.addWidget(fine)
        self.training_motors.amount.valueChanged.connect(
            lambda n: self.training_motors.buttons["Z", 1].setEnabled(n == 1))
        self.training_motors.buttons["Z", 1].setToolTip("До референса Z+ доступен только по одному микрошагу")
        self.trim_stop = QShortcut(QKeySequence("Esc"), self.home_dialog)
        self.trim_stop.setAutoRepeat(False)
        self.trim_stop.activated.connect(self.stop_button.click)
        training = QGroupBox("Обучение датчиков")
        options.addWidget(training)
        teach = QVBoxLayout(training)
        self.edge_summary = QLabel()
        self.edge_summary.setWordWrap(True)
        teach.addWidget(self.edge_summary)
        self.teach_pair = attach_button(teach, "Обучить X и Y по текущей позе…", lambda: self._joint_home(False, teach=True))
        self.teach_shoulder = attach_button(teach, "Обучить только Y…", lambda: self._optical_home(True))
        self.clear_training = attach_button(teach, "Сбросить обучение X и Y…", self._clear_training)
        for button in (self.home_pair, self.home_shoulder, self.center_shoulder, self.reference_button,
                       self.teach_pair, self.teach_shoulder, self.clear_training):
            button.setAutoDefault(False)
        attach_button(options, "Закрыть", self.home_dialog.reject)
        return group

    def _speed_changed(self, speed):
        with QSignalBlocker(self.speed_slider):
            self.speed_slider.setValue(round(speed))

    def _select_step(self, index):
        self.step.setValue(JOG_STEPS[index])

    def _sync_step_slider(self, step):
        closest = min(range(len(JOG_STEPS)), key=lambda index: abs(JOG_STEPS[index] - step))
        with QSignalBlocker(self.step_slider):
            self.step_slider.setValue(closest)

    def _anchor_controls(self):
        group = QGroupBox("Замеры центров клеток")
        layout = QVBoxLayout(group)
        selected = QHBoxLayout()
        layout.addLayout(selected)
        self.mark_selected = attach_button(selected, "Записать клетку", lambda: self._mark(self._teach_cell))
        self.remove_selected = attach_button(selected, "Удалить замер", self._remove_mark)
        corrections = QHBoxLayout()
        self.local_xy = QCheckBox("Локальные поправки XY")
        self.local_xy.setToolTip("Сохранять точные XY замеров и распределять отклонения по соседним клеткам.")
        self.local_z = QCheckBox("+ Z")
        self.local_z.setToolTip("Локальные поправки XYZ. Выдерживайте один зазор над доской. "
                                "Высоты захвата и отпускания задаются относительно первой записанной клетки.")
        for field in (self.local_xy, self.local_z):
            field.clicked.connect(self._change_fit)
            corrections.addWidget(field)
        layout.addLayout(corrections)
        quick = QHBoxLayout()
        self.mark_buttons = {}
        for cell in CALIBRATION_SQUARES:
            button = attach_button(quick, f"Записать {cell}", lambda checked=False, name=cell: self._mark(name))
            self.mark_buttons[cell] = button
        layout.addLayout(quick)
        under = QHBoxLayout()
        self.undo_mark = attach_button(under, "Отменить замер", self._undo_mark)
        self.new_map = attach_button(under, "Новая карта", self._new_map)
        layout.addLayout(under)
        return group

    def _report_controls(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.map_page = QWidget()
        self.map_page.setObjectName("card")
        map_layout = QHBoxLayout(self.map_page)
        self.board_map = BoardView(coordinates=True)
        self.board_map.picked.connect(self._pick_cell)
        map_layout.addWidget(self.board_map, 4)
        detail = QVBoxLayout()
        self.cell_name = QLabel()
        self.cell_name.setWordWrap(True)
        self.cell_name.setObjectName("title")
        detail.addWidget(self.cell_name)
        self.cell_xyz = QLabel()
        self.cell_xyz.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.cell_xyz.setObjectName("readout")
        detail.addWidget(self.cell_xyz)
        self.cell_detail = QLabel()
        self.cell_detail.setWordWrap(True)
        self.cell_detail.setTextFormat(Qt.TextFormat.PlainText)
        detail.addWidget(self.cell_detail)
        self.keep_cell_z = QCheckBox("Над клеткой на текущей Z")
        self.keep_cell_z.setChecked(True)
        self.keep_cell_z.setToolTip("Для калибровки на пустой доске. Весь путь пройдёт на текущей высоте, "
                                   "включая переход через референс. Снимите галочку для перехода к XYZ из карты.")
        self.direct_xyz = QCheckBox("Напрямую по XYZ")
        self.direct_xyz.setToolTip("К точке карты одним движением без подъёма. Проверьте зазор по всему пути.")
        for mode, other in ((self.keep_cell_z, self.direct_xyz), (self.direct_xyz, self.keep_cell_z)):
            mode.toggled.connect(lambda checked, peer=other: self._cell_mode_changed(checked, peer))
            detail.addWidget(mode)
        self.compare_cell = attach_button(detail, "Сверить точку", self._compare_cell)
        self.compare_cell.setToolTip("Подведите захват вручную к центру и сравните текущие XYZ с картой")
        self.cell_to_xyz = attach_button(detail, "Взять XY в «XYZ»", self._cell_to_xyz)
        self.cell_to_xyz.setToolTip("Заполнить поля XYZ на высоте переноса без движения руки")
        self.compare_branches = attach_button(detail, "Сравнить B−1 и B1", self._compare_branches)
        detail.addStretch()
        legend = QLabel("Точки — замеры\nКрасный — есть ошибки\nЖёлтый — доступны не все переносы")
        legend.setWordWrap(True)
        legend.setObjectName("muted")
        detail.addWidget(legend)
        map_layout.addLayout(detail, 2)
        self.tabs.addTab(self.map_page, "Доска")
        self.table = QTableWidget(0, 6)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels(("Клетка", "X, мм", "Y, мм", "Z замера, мм", "Δ XY, мм", "Δ Z, мм"))
        self.table.setColumnHidden(5, True)
        self.table.horizontalHeaderItem(5).setToolTip("Поправка к захвату и отпусканию относительно базовой клетки")
        self.table.horizontalHeaderItem(4).setToolTip("Отклонение замера от общей сетки до локальных поправок")
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._refresh)
        self.tabs.addTab(self.table, "Координаты")
        self.routes = QPlainTextEdit()
        self.routes.setReadOnly(True)
        self.tabs.addTab(self.routes, "Траектории")
        self.xyz_page = self._absolute_controls()
        self.tabs.addTab(self.xyz_page, "XYZ и захват")
        self.joint_view = JointView()
        self.joint_view.picked.connect(self._pick_cell)
        self.tabs.addTab(self.joint_view, "Плечи")
        layout.addWidget(self.tabs)
        actions = QHBoxLayout()
        self.load_button = attach_button(actions, "Открыть карту…", self._load_map)
        self.goto_button = attach_button(actions, "Над клеткой", self._goto_cell)
        self.goto_button.setProperty("role", "primary")
        self.check_button = QPushButton("Проверить карту")
        self.check_button.clicked.connect(self._calculate)
        self.save_button = QPushButton("Сохранить карту…")
        self.save_button.clicked.connect(self._save)
        actions.addStretch()
        actions.addWidget(self.check_button)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)
        return panel

    def _pick_cell(self, square):
        self._teach_cell = chess.square_name(square)
        if self.report is None:
            self._refresh()
        else:
            self.table.selectRow(square)

    def _compare_branches(self):
        self.tabs.setCurrentWidget(self.joint_view)

    def _map_tab_changed(self):
        if self.tabs.currentWidget() is self.joint_view and self.report:
            if self._selected_cell() is None:
                self._pick_cell(chess.D4)
            self._refresh()

    def _selected_cell(self):
        row = self.table.currentRow()
        if self.report is None or row < 0 or not self.table.selectedItems():
            return None
        return chess.square_name(row)

    def _cell_mode_changed(self, checked, other):
        if checked:
            with QSignalBlocker(other):
                other.setChecked(False)
        self._refresh()

    def _render_map(self, manual, ready):
        cell = self._selected_cell()
        view = self.board_map
        if self.report:
            self._teach_cell = cell
        selected = self._teach_cell
        measured = selected in self.anchors
        view.selected = chess.parse_square(selected) if selected else None
        verb = "Перезаписать" if measured else "Записать"
        self.mark_selected.setText(f"{verb} {selected or 'клетку'}")
        self.mark_selected.setEnabled(manual and ready and selected is not None)
        self.remove_selected.setEnabled(manual and measured)
        self.local_xy.setEnabled(manual)
        self.local_z.setEnabled(manual)
        base = next(iter(self.anchors), None)
        self.local_z.setText(f"+ Z от {base}" if base and self.local_z.isChecked() else "+ Z")
        for name, button in self.mark_buttons.items():
            button.setText(f"✓ {name}" if name in self.anchors else f"Записать {name}")
            button.setToolTip(f"Перезаписать {name} · {describe_point(self.anchors[name])}"
                              if name in self.anchors else f"Записать текущие XYZ для {name}")
        view.anchors = {chess.parse_square(name) for name in self.anchors}
        view.update()
        self.keep_cell_z.setEnabled(manual)
        self.direct_xyz.setEnabled(manual)
        direct = self.direct_xyz.isChecked()
        keep_z = self.keep_cell_z.isChecked()
        point = Point(**self.report["cells"][cell]) if cell else None
        goto_z = self.arm.position.z if keep_z and ready else None
        if not keep_z and point is not None:
            goto_z = point.z
        if direct:
            label = f"Напрямую в {cell}" if cell else "Напрямую по XYZ"
            hint = self.direct_xyz.toolTip()
        elif keep_z:
            label = f"Над {cell}" if cell else "Над клеткой"
            hint = "Движение на текущей Z. Проверьте, что путь свободен."
        else:
            label = f"В точку {cell}" if cell else "В точку карты"
            hint = "Перейти по XY на высоте переноса, затем выставить Z из карты."
        self.goto_button.setText(f"{label} · Z {goto_z:g}" if cell and goto_z is not None else label)
        self.goto_button.setToolTip(hint)
        self.goto_button.setEnabled(manual and ready and cell is not None)
        self.compare_cell.setEnabled(manual and ready and cell is not None)
        self.cell_to_xyz.setEnabled(manual and cell is not None)
        self.compare_branches.setEnabled(manual and cell is not None)
        self.tabs.setTabEnabled(self.tabs.indexOf(self.joint_view), self.report is not None)
        self.cell_xyz.setVisible(bool(cell or measured))
        if not self.report:
            view.tips = {chess.parse_square(name): f"{name}   {describe_point(point)} мм"
                         for name, point in self.anchors.items()}
        if not cell:
            if self.report:
                checks = self.report["checks"]
                self.cell_name.setText(f'{checks["reachable_cells"]} из 64 клеток')
                self.cell_detail.setText(
                    f'Прямых переносов проверено {checks["checked_pairs"]}. '
                    'Выберите клетку, чтобы увидеть координаты и доступные ветви локтя.'
                )
            else:
                self.cell_name.setText(f"Клетка  {selected}" if selected else "Выберите клетку")
                if measured:
                    point = self.anchors[selected]
                    self.cell_xyz.setText(f"Замер\nX   {point.x:.3f}\nY   {point.y:.3f}\nZ   {point.z:.3f}")
                self.cell_detail.setText(
                    "В центре каждой клетки выставьте одинаковый зазор над доской. "
                    "Запишите минимум 3 клетки вне одной прямой. Для точности добавьте углы и центр."
                )
            return
        info = self.report["diagnostics"][cell]
        self.cell_name.setText(f"Клетка  {cell}")
        self.cell_xyz.setText(f"X   {point.x:.3f}\nY   {point.y:.3f}\nZ   {point.z:.3f}")
        branches = " и ".join(f"B{branch}" for branch in info["branches"])
        if direct:
            lines = [f"Напрямую до Z {point.z:g} мм. Проверьте зазор по всему пути."]
        else:
            lines = [f"Перенос Z {self.config.travel_z:g} мм · из референса {branches or 'нет пути'}"]
            if ready and keep_z:
                lines.insert(0, f"Без подъёма · Z {goto_z:g} мм")
            elif not keep_z:
                lines.insert(0, f"Цель по карте · Z {point.z:g} мм")
        if self.calibration.local_z:
            delta = self.calibration.z_offset(chess.parse_square(cell))
            lines.append(f"ΔZ от {self.calibration.z_reference} · {delta:+.3f} мм")
            if not info["issues"]:
                symbol = self.piece_type.currentData()
                grip, release = self.config.piece_z(chess.Piece.from_symbol(symbol))
                lines.append(f"{PIECE_NAMES[symbol]} · захват {grip + delta:.2f} / отпускание {release + delta:.2f} мм")
        if measured:
            deviation = self.report["fit"]["deviation_xy_mm"][cell]
            lines.append(f"Замер от общей сетки XY: {deviation:.2f} мм")
        if info["issues"]:
            lines.append(info["issues"][0])
        if info["blocked_transfers"]:
            blocked = info["blocked_transfers"]
            lines.append("Нет прямого пути в " + ", ".join(blocked[:6]) + ("…" if len(blocked) > 6 else ""))
        active_branch = None
        if manual and ready:
            try:
                if direct:
                    commands = self.arm.plan_jog(point, speed=self.speed.value())
                elif keep_z:
                    commands = self.arm.plan_move_above(point, speed=self.speed.value(), keep_z=True)
                else:
                    commands = self.arm.plan_move_to(point, speed=self.speed.value())
            except ValueError as error:
                lines.append(f"Путь недоступен. {error}")
                self.goto_button.setEnabled(False)
            else:
                if commands:
                    last = commands[-1]
                    active_branch = last.branch
                    route_z = goto_z if keep_z else self.arm.config.travel_z
                    park = replace(self.arm.config.reference, z=route_z).rounded()
                    here = self.arm.position
                    through_park = (here.x, here.y) != (park.x, park.y) and any(
                        c.position == park for c in commands[:-1]
                    )
                    via = "через референс" if through_park else "напрямую"
                    _, elbow = joint_angles(last.position.x, last.position.y,
                                            self.config.link1, self.config.link2, last.branch)
                    lines.append(f"Сейчас {via} · B{last.branch}")
                    lines.append(f"Плечо {degrees(last.shoulder):+z.1f}° · локоть {degrees(elbow):+z.1f}°")
                else:
                    lines.append("Захват уже над клеткой." if keep_z else "Захват уже в точке карты.")
                    self.goto_button.setEnabled(False)
        self.cell_detail.setText("\n".join(lines))
        if self.tabs.currentWidget() is self.joint_view:
            self.joint_view.show_cell(self.config, self.calibration, view.selected, active_branch)

    def _compare_cell(self):
        cell = self._selected_cell()
        if cell and self.arm and self.arm.ready:
            target = Point(**self.report["cells"][cell])
            here = self.arm.position
            dx, dy, dz = here.x - target.x, here.y - target.y, here.z - target.z
            self.status.setText(f"{cell} · текущая точка минус карта. ΔX {dx:+.2f}  ΔY {dy:+.2f}  "
                                f"ΔZ {dz:+.2f} мм. Отклонение в плоскости {hypot(dx, dy):.2f} мм.")

    def _cell_to_xyz(self):
        cell = self._selected_cell()
        if cell:
            point = self.report["cells"][cell]
            for key, field in self.absolute.items():
                field.setValue(self.config.travel_z if key == "z" else point[key])
            self.tabs.setCurrentWidget(self.xyz_page)
            self.status.setText(f"Подставлены XY клетки {cell} и Z переноса. Рука остаётся на месте.")

    def _pick_trial(self, square):
        field = self.trial_target if self._picking_target else self.trial_source
        self._picking_target = not self._picking_target
        field.setCurrentIndex(field.findData(square))
        self._refresh()

    def _swap_trial(self):
        start, end = self.trial_source.currentIndex(), self.trial_target.currentIndex()
        self._picking_target = False
        with QSignalBlocker(self.trial_source):
            self.trial_source.setCurrentIndex(end)
        self.trial_target.setCurrentIndex(start)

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
        self.trial_steps.setAlternatingRowColors(True)
        self.trial_steps.setHorizontalHeaderLabels(("Этап", "Цель, мм / команда", "Ветвь", "Подтверждение"))
        header = self.trial_steps.horizontalHeader()
        for column in (0, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.trial_steps.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        selection = QHBoxLayout()
        self.trial_board = BoardView()
        self.trial_board.picked.connect(self._pick_trial)
        self.trial_board.setAccessibleName("Выбор начальной и конечной клетки")
        self._picking_target = False
        trial_left = QVBoxLayout()
        self.trial_select = QLabel()
        self.trial_select.setAlignment(Qt.AlignmentFlag.AlignCenter)
        trial_left.addWidget(self.trial_select)
        trial_left.addWidget(self.trial_board, 1)
        selection.addLayout(trial_left, 2)
        selection.addWidget(self.trial_steps, 3)
        layout.addLayout(selection, 1)
        self.trial_progress = QProgressBar()
        self.trial_progress.setTextVisible(False)
        self.trial_progress.setFixedHeight(5)
        self.trial_progress.hide()
        layout.addWidget(self.trial_progress)

        buttons = QHBoxLayout()
        self.swap_trial = attach_button(buttons, "Поменять клетки местами", self._swap_trial)
        buttons.addStretch()
        self.trial_check = attach_button(buttons, "Проверить маршрут", self._check_trial)
        self.trial_run = attach_button(buttons, "Выполнить на руке…", self._run_trial)
        self.trial_run.setProperty("role", "primary")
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
        self.send_xyz.setProperty("role", "primary")
        layout.addLayout(row)
        path_hint = QLabel("При смене X или Y рука идёт на высоте переноса, затем доводит Z до цели.")
        path_hint.setWordWrap(True)
        layout.addWidget(path_hint)
        row = QHBoxLayout()
        self.park = attach_button(row, "К референсу", self._park_arm)
        self.park.setToolTip("Вернуться по координатам без поиска по датчикам")
        self.xyz_rehome = attach_button(row, "Найти референс", self._rehome)
        self.xyz_reference_hint = QLabel()
        self.xyz_reference_hint.setWordWrap(True)
        self.xyz_reference_hint.setObjectName("muted")
        row.addWidget(self.xyz_reference_hint, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.wait_label = QLabel()
        layout.addWidget(self.wait_label)
        self.record_wait = attach_button(row, "Запомнить текущую XYZ", self._record_wait)
        self.goto_wait = attach_button(row, "К точке ожидания", self._goto_wait)
        self.reset_wait = attach_button(row, "Сбросить точку", lambda: self._set_wait(None, None))
        layout.addLayout(row)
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
            field.setKeyboardTracking(False)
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
        layout.addLayout(row)
        self.record_slot = attach_button(layout, "Записать текущую XY как слот…", self._record_slot)
        self.piece_hint = QLabel()
        self.piece_type.currentIndexChanged.connect(self._show_piece_z)
        self.piece_type.currentIndexChanged.connect(self._refresh)
        layout.addWidget(self.piece_hint)
        self._show_piece_z()
        self.settings_save = attach_button(layout, "Сохранить профиль", self._save_profile_button)
        layout.addStretch()
        return panel

    def _console_controls(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        sensors = QGroupBox("Оптодатчики · проверка без движения")
        sensor_layout = QVBoxLayout(sensors)
        row = QHBoxLayout()
        self.sensor_empty = None
        self.sensor_badges = {}
        for axis in "YXZ":
            badge = self.sensor_badges[axis] = QLabel()
            row.addWidget(badge)
        self.sensor_zero = attach_button(row, "Запомнить пустые вилки", lambda: self._read_sensors(True))
        self.sensor_read = attach_button(row, "Проверить M119", lambda: self._read_sensors(False))
        self.sensor_series = attach_button(row, "50 замеров", self._sample_sensors)
        self.sensor_series.setToolTip("Оставьте флажки неподвижными. Проверьте кабель при свободной вилке.")
        sensor_layout.addLayout(row)
        self.sensor_hint = QLabel()
        self.sensor_hint.setWordWrap(True)
        sensor_layout.addWidget(self.sensor_hint)
        layout.addWidget(sensors)
        self._show_sensors(None)
        commands = QHBoxLayout()
        self.serial_shortcuts = []
        for label, command in (("Позиция  M114", "M114"), ("Прошивка  M115", "M115"), ("Ожидание  M400", "M400")):
            button = attach_button(commands, label, lambda checked=False, cmd=command: self._quick_serial(cmd))
            self.serial_shortcuts.append(button)
        commands.addStretch()
        attach_button(commands, "Сохранить журнал…", self._export_log)
        layout.addLayout(commands)
        self.serial_log = QPlainTextEdit()
        self.serial_log.setObjectName("console")
        self.serial_log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.serial_log.setReadOnly(True)
        self.serial_log.document().setMaximumBlockCount(2000)
        layout.addWidget(self.serial_log, 1)
        row = QHBoxLayout()
        self.serial_input = HistoryLine()
        self.serial_input.setAccessibleName("Команда Arduino")
        self.serial_input.setPlaceholderText("Одна команда · ↑ ↓ история")
        self.serial_input.setToolTip("G0/G1 X Y Z F · G4 T · M3/M5 T · M106/M107 · M114/M115/M119 · M400 · M18")
        layout.addWidget(QLabel("G0/G1 — прямой ход по XYZ  ·  G4 T — пауза в секундах  ·  M3/M5 — захват  ·  M18 — снять удержание"))
        self.serial_input.returnPressed.connect(self._send_serial)
        row.addWidget(self.serial_input, 1)
        self.serial_send = attach_button(row, "Отправить", self._send_serial)
        attach_button(row, "Очистить", self.serial_log.clear)
        layout.addLayout(row)
        return panel

    def _show_sensors(self, levels):
        self.sensor_levels = levels
        for axis, name in (("Y", "Плечо"), ("X", "Локоть"), ("Z", "Z")):
            value = "—" if levels is None else levels[axis]
            changed = self.sensor_empty is not None and levels is not None and value != self.sensor_empty[axis]
            suffix = " · изменился" if changed else ""
            set_badge(self.sensor_badges[axis], f"{name}  {axis}−  {value}{suffix}", changed)
        if levels is not None:
            hint = ("Вставьте флажок и повторите проверку, затем выньте и проверьте возврат."
                    if self.sensor_empty else "Для сравнения запомните уровни при свободных вилках.")
            self.sensor_hint.setText(f"Замер {datetime.now():%H:%M:%S}. {hint} Отключённый вход может показывать 1.")

    def _sample_sensors(self):
        if not self.sensor_series.isEnabled() or self.pending is not None:
            return
        transport = self.arm.transport
        self.sensor_hint.setText("50 замеров без движения. Оставьте флажки неподвижными.")

        def sample():
            levels = transport.command("M119")
            changes = dict.fromkeys("XYZ", 0)
            for _ in range(49):
                current = transport.command("M119")
                for axis in changes:
                    changes[axis] += current[axis] != levels[axis]
                levels = current
            return levels, changes

        def measured(result):
            levels, changes = result
            self._show_sensors(levels)
            counts = "   ·   ".join(f"{axis}− {count}" for axis, count in changes.items())
            self.sensor_hint.setText(
                f"Смены сигнала за 50 замеров   {counts}. При неподвижных флажках ожидается 0 смен. "
                "Постоянная 1 возможна при обрыве. Проверьте также свободную вилку."
            )

        self._submit(sample, measured)

    def _read_sensors(self, remember):
        if self.pending is not None or self.game is not None or not self.sensor_read.isEnabled():
            return
        transport = self.arm.transport

        def measured(levels):
            if remember:
                self.sensor_empty = levels
            self._show_sensors(levels)

        self._submit(lambda: transport.command("M119"), measured)

    def _quick_serial(self, command):
        draft = self.serial_input.text()
        self.serial_input.setText(command)
        self._send_serial()
        self.serial_input.setText(draft)

    def _export_log(self):
        name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить журнал обмена", f"scara-{datetime.now():%Y%m%d-%H%M%S}.log", "Журнал (*.log *.txt)")
        if not name:
            return
        try:
            with Path(name).open("x", encoding="utf-8") as file:
                file.write(self.serial_log.toPlainText() + "\n")
        except FileExistsError:
            self.status.setText("Файл журнала уже существует. Выберите другое имя.")
        except OSError as error:
            self.status.setText(f"Ошибка записи журнала. {error}")
        else:
            self.status.setText(f"Журнал сохранён в {name}")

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
        idle = self.pending is None and not self.closing
        connected = self.arm is not None
        live = (connected and not self.arm.faulted and not self.arm.transport.faulted
                and not self.arm.transport.closed and not self.disconnecting)
        ready = live and self.arm.ready
        self.activity.setVisible(not idle)
        checked = live and getattr(self.arm.transport, "supports_checked_commands", False)
        set_badge(self.connection_badge, ("USB · CRC16" if checked else "USB подключён") if live else "USB отключён", live)
        self.connection_badge.setToolTip(
            "Контрольная сумма команды и номер подтверждения. Сверка позиции через M114."
            if checked else "Проверка CRC16 требует обновлённой прошивки robotArm." if live else ""
        )
        set_badge(self.reference_badge, "Референс задан" if ready else "Нет референса", ready)
        if self.report:
            count = self.report["checks"]["reachable_cells"]
            label = f"Карта  {count}/64" + ("  ·  не сохранена" if self._map_dirty else "")
        else:
            label = f"Замеры  {len(self.anchors)} / 64"
        set_badge(self.map_badge, label, bool(self.report))
        self.map_badge.setToolTip(self.map_path)
        self.profile_hint.setText(self._profile_error or
                                  f"Звенья {self.config.link1:g} / {self.config.link2:g} мм    ·    Z переноса {self.config.travel_z:g} мм")
        manual = idle and self.game is None
        setup = manual and not connected
        self.port.setEnabled(setup)
        self.scan.setEnabled(setup)
        if self.settings.config != self.config:
            self._reset_settings()
        self.settings.setEnabled(manual and not self.disconnecting)
        self.settings.heights.set_current(self.arm.position.z if ready and idle else None)
        for i in range(1, self.settings.tabs.count()):
            self.settings.tabs.setTabEnabled(i, setup)
        if connected:
            self.settings.tabs.setCurrentIndex(0)
        self.settings.apply.setText("Применить и сохранить" if self.profile_path else "Применить на сеанс")
        self.z_direction.setText("Z+ вверх · Z− вниз" if self.config.z_positive_up else "Z− вверх · Z+ вниз")
        self.connect_button.setEnabled(setup)
        optical = live and getattr(self.arm.transport, "supports_shoulder_home", False)
        centering = live and getattr(self.arm.transport, "supports_shoulder_center", False)
        calibrated = live and getattr(self.arm.transport, "supports_rehome", False)
        needs_update = bool(self.shoulder_edges or self.elbow_edges) and not calibrated
        for button, cap in ((self.home_pair, "pair_home"), (self.home_all, "full_home")):
            button.setVisible(connected and not self.arm.ready)
            button.setEnabled(manual and live and not needs_update and getattr(self.arm.transport, cap, False))
            button.setToolTip("Для обученного нуля обновите прошивку Mega" if needs_update else "")
        self.home_more.setVisible(connected and not self.arm.ready)
        self.home_more.setEnabled(manual and live and not ready)
        self.teach_pair.setEnabled(manual and calibrated and not ready)
        self.clear_training.setEnabled(manual and live and not ready and bool(self.shoulder_edges or self.elbow_edges))
        trim = manual and live and getattr(self.arm.transport, "motor_trim", False)
        self.board_motors.refresh(self.arm if live else None, trim and ready, self.sensor_levels)
        self.training_motors.refresh(self.arm if live else None, trim and not ready, self.sensor_levels)
        self.trim_stop.setEnabled(live and not ready and (not idle or self.arm.trim_origin is not None))
        self.jog_modes.setTabVisible(1, bool(ready))
        self.rehome.setVisible(ready)
        if ready:
            arm = self.arm
            supported = (not arm.reference_axes or
                         (calibrated and arm.transport.full_home if arm.reference_axes == "ZXY"
                          else getattr(arm.transport, "repeat_joints", False)))
            self.rehome.setText(f"Повторить · {arm.repeat_label()}…")
            self.rehome.setEnabled(manual and supported)
            self.rehome.setToolTip("Повторить режим подключения без изменения карты" if supported else
                                   "Для повтора без Z обновите прошивку Mega")
        optical_repeat = ready and bool(self.arm.reference_axes)
        self.xyz_rehome.setEnabled(optical_repeat and self.rehome.isEnabled())
        if not ready:
            hint = "Сначала задайте референс"
        elif not optical_repeat:
            hint = "Ручной режим · без датчиков"
        elif not supported:
            hint = "Обновите прошивку Mega"
        else:
            hint = self.arm.repeat_label()
        self.xyz_reference_hint.setText(hint)
        self.xyz_rehome.setToolTip(self.rehome.toolTip() if optical_repeat else hint)
        if not live or ready:
            self.home_dialog.reject()
        self.center_shoulder.setVisible(connected and not self.arm.ready)
        self.center_shoulder.setEnabled(manual and centering)
        self.center_shoulder.setToolTip("Середина двух краёв без обучения. Локоть и Z вручную."
                                        if centering else "Обновите прошивку robotArm для поиска центра")
        for button in (self.teach_shoulder, self.home_shoulder):
            button.setVisible(connected and not self.arm.ready)
            button.setEnabled(manual and optical and (button is self.teach_shoulder or bool(self.shoulder_edges)))
            button.setToolTip("Обновите прошивку robotArm" if not optical else
                              "Локоть и Z выставляются вручную. Старт с перекрытым Y−." if button.isEnabled()
                              else "Сначала обучите плечо в точном референсе")
        self.reference_button.setVisible(connected and not self.arm.ready)
        self.reference_button.setEnabled(manual and connected and not self.arm.faulted)
        self.stop_button.setEnabled((connected or self.connect_cancel is not None) and not self.disconnecting)
        self.stop_shortcut.setEnabled(self.stop_button.isEnabled())
        self.undo_mark.setEnabled(manual and bool(self._mark_history))
        self.new_map.setEnabled(manual)
        for field in (self.step, self.step_slider, self.speed, self.speed_slider, self.copy_xyz, self.send_xyz, self.park,
                      self.record_pick, self.record_release, self.record_slot,
                      *self.absolute.values(), *self.moves, *self.quick_moves.values(),
                      *self.mark_buttons.values()):
            field.setEnabled(ready and manual)
        wait = self.config.wait_xyz
        repeat = self.arm.repeat_label(after_move=True) if ready else "Режим подключения без поиска Z"
        self.wait_label.setText(f"После хода · {repeat}" if self.config.rehome_after_move else
                                "После хода · референс" if wait is None else
                                f"Ожидание после хода · {describe_point(Point(*wait))} мм · B{self.config.wait_branch}")
        self.record_wait.setEnabled(ready and manual)
        self.goto_wait.setEnabled(ready and manual and wait is not None)
        self.reset_wait.setEnabled(manual and wait is not None)
        self.jog_branch.setEnabled(ready and manual and self.arm.transport.supports_scara_branch)
        if ready and idle:
            arm = self.arm
            _, elbow = joint_angles(arm.position.x, arm.position.y, arm.config.link1, arm.config.link2, arm.branch)
            self.joint_position.setText(
                f"B{arm.branch}     Плечо {degrees(arm.shoulder):+z.1f}°     Локоть {degrees(elbow):+z.1f}°"
            )
        elif not ready:
            self.joint_position.setText("Ветвь —     Плечо —     Локоть —")
        for button in self.gripper_buttons:
            button.setEnabled(manual and connected and not self.disconnecting and self.arm.gripper_ready)
        for field in self.angles.values():
            field.setEnabled(manual)
        self.piece_type.setEnabled(manual)
        self.xyz.setText(describe_point(self.arm.position) if ready else
                         "Удержание · ноль не задан" if live and self.arm.trim_origin is not None else
                         "X —     Y —     Z —")
        limits = self.arm.transport.servo_limits if connected else None
        self.servo_hint.setText(
            f"Углы из прошивки: закрытие {limits[0]}°, открытие {limits[1]}°. SG90 управляется углом."
            if limits else "SG90 управляется углом. Усилие захвата не измеряется."
        )
        self.check_button.setEnabled(manual and len(self.anchors) >= 3)
        self.save_button.setEnabled(manual and self.report is not None)
        self.load_button.setEnabled(manual)
        self._render_map(manual, ready)
        supported = live and getattr(self.arm.transport, "supports_endstops", False)
        self.sensor_read.setEnabled(manual and supported)
        self.sensor_zero.setEnabled(manual and supported)
        self.sensor_series.setEnabled(manual and supported and not ready)
        if not supported:
            self.sensor_empty = None
            self._show_sensors(None)
            self.sensor_hint.setText("Обновите прошивку robotArm для M119." if live else "Подключите Arduino по USB.")
        elif self.sensor_levels is None:
            self.sensor_hint.setText("Освободите вилки и запомните уровни. Референс не требуется.")
        for shortcut in self.serial_shortcuts:
            shortcut.setEnabled(manual and live)
        self.serial_input.setEnabled(manual and live)
        self.serial_send.setEnabled(manual and live)
        self.settings_save.setEnabled(manual and self.profile_path is not None)
        self.profile_menu.setEnabled(manual)
        self.camera.set_locked(not manual)
        self.game_panel.refresh(self.game, idle and not self.game_closing)
        if idle and self._last_trial_pose and (not ready or self._last_trial_pose != (self.arm.position, self.arm.branch)):
            self.trial_steps.setRowCount(0)
            self._last_trial_pose = None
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
            hint = "Для снятия фигуры задайте свободный слот в «Настройки → Слоты и резерв» или запишите его по XYZ."
        else:
            hint = f"Скорость {self.speed.value():g} мм/с из «Ручного подвода». Начало из текущей позы."
        self.trial_hint.setText(hint)
        self.trial_board.setEnabled(manual)
        self.swap_trial.setEnabled(manual)
        source, target = self.trial_source.currentData(), self.trial_target.currentData()
        self.trial_board.selected = source
        self.trial_board.target = target
        self.trial_board.pieces = {source: chess.Piece.from_symbol(self.trial_piece.currentData().upper())}
        if capture:
            self.trial_board.pieces[target] = chess.Piece.from_symbol(self.trial_occupant.currentData())
        self.trial_board.update()
        self.trial_select.setText("Выберите клетку назначения" if self._picking_target else "Выберите клетку отправления")
        if not self.trial_steps.rowCount():
            self.trial_progress.hide()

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
        self.trial_progress.hide()
        self.trial_steps.setRowCount(len(commands))
        self._last_trial_pose = (self.arm.position, self.arm.branch)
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
            f"Уберите остальные фигуры с доски. Рука выполнит {start} → {end} на скорости {speed:g} мм/с."
            + (f"\nПосле хода · {arm.repeat_label(after_move=True)}. Освободите дугу движения." if arm.config.rehome_after_move else ""),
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

        self._last_trial_pose = None
        self.trial_progress.setRange(0, self.trial_steps.rowCount())
        self.trial_progress.setValue(0)
        self.trial_progress.show()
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
                self.trial_progress.setValue(row + 1)
                self.trial_steps.scrollToItem(item)

    def _reset_settings(self):
        index = 0
        if hasattr(self, "settings"):
            index = self.settings.tabs.currentIndex()
            self.settings_layout.removeWidget(self.settings)
            self.settings.hide()
            self.settings.deleteLater()
        panel = self.settings = ArmSettings(self.config, self.settings_page)
        self.settings_layout.addWidget(panel)
        panel.tabs.setCurrentIndex(index if self.arm is None else 0)
        panel.apply.clicked.connect(self._apply_settings)
        panel.reset.clicked.connect(self._discard_settings)

    def _discard_settings(self):
        self._reset_settings()
        self._refresh()

    def _apply_settings(self):
        panel = self.settings
        try:
            if self.arm:
                settings = replace(self.config, **panel.heights.values())
            else:
                settings = panel.values()
        except ValueError as error:
            panel.error.setText(str(error))
            return
        if self.arm:
            arm = self.arm
            if arm.ready and settings.lower_z != arm.config.lower_z and getattr(arm.transport, "positive_z", False):
                self._submit(lambda: arm.transport.command(f"M674 Z{settings.lower_z:.3f}"),
                             lambda _: self._apply_heights(settings, "Предел Z и высоты обновлены."))
            else:
                self._apply_heights(settings, "Высоты Z обновлены.")
            return
        links_changed = (settings.link1, settings.link2) != (self.config.link1, self.config.link2)
        if links_changed and not self._may_replace_marks():
            return
        self.config = settings
        self.trial_steps.setRowCount(0)
        if links_changed:
            self._clear_marks()
            self._mark_history.clear()
            self._map_dirty = False
            self.map_path = self._saved_map_path = ""
        elif self.calibration is not None:
            self._show_report(self.calibration, select_tab=False)
        self.status.setText("Настройки применены.")
        panel.error.clear()
        self._show_piece_z()
        self._save_profile()
        self._refresh()

    def _apply_heights(self, settings, message):
        if self.arm is not None:
            self.arm.config = replace(
                self.arm.config, min_z=settings.min_z, max_z=settings.max_z, z_positive_up=settings.z_positive_up,
                travel_z=settings.travel_z, grip_z=settings.grip_z, release_z=settings.release_z,
                piece_heights=settings.piece_heights, clearance=settings.clearance,
                rehome_after_move=settings.rehome_after_move,
            )
        self.config = settings
        if self.calibration is not None:
            self._show_report(self.calibration, select_tab=False)
        self._show_piece_z()
        self.status.setText(message)
        self._save_profile()
        self._refresh()

    def current_profile(self):
        # A changed step or speed can autosave while a new map is incomplete.
        # Only an explicitly opened or saved map should survive a restart.
        selected = self._saved_map_path if self._map_dirty else self.map_path
        return WorkbenchSettings(self.config, selected, self.camera.settings, self.game_panel.settings(),
                                 self.speed.value(), self.step.value(), self.shoulder_edges, self.elbow_edges)

    def _read_profile_bytes(self):
        if self.profile_path is not None and self.profile_path.exists():
            return self.profile_path.read_bytes()
        return None

    def _write_profile(self, profile):
        if self._profile_file == self.profile_path and self._profile_bytes != self._read_profile_bytes():
            raise ValueError("Файл профиля изменён снаружи. Сделайте копию и заново откройте приложение.")
        profile.save(self.profile_path, backup=True)
        self._profile_file = self.profile_path
        self._profile_bytes = self._read_profile_bytes()
        self._profile_error = ""

    def restore_profile(self, profile):
        if (self.arm is not None or self.pending is not None or self.game is not None or self.closing
                or self.camera.source is not None or self.camera.busy):
            raise ValueError("Остановите игру, просмотр камеры и отключите руку перед сменой профиля.")
        profile = replace(profile, arm=top_zero(profile.arm))
        if self.profile_path is not None:
            self._write_profile(profile)
        self.config = profile.arm
        self._clear_marks()
        self._mark_history.clear()
        self._map_dirty = False
        self.shoulder_edges = profile.shoulder_edges
        self.elbow_edges = profile.elbow_edges
        self.map_path = self._saved_map_path = profile.map_path
        if self.map_path:
            self._read_map(Path(self.map_path), remember=False)
        self.camera.restore_settings(profile.camera)
        self.game_panel.restore_settings(profile.game)
        self.port.setCurrentText(self.config.port)
        self.step.setValue(profile.step_mm)
        self.speed.setValue(profile.jog_speed or self.config.speed)
        self.jog_branch.setCurrentIndex(0)
        for field in self.absolute.values():
            field.setValue(0)
        for key, field in self.angles.items():
            with QSignalBlocker(field):
                angle = getattr(self.config, key)
                field.setValue(-1 if angle is None else angle)
        self._show_piece_z()
        self._refresh()
        self.status.setText("Профиль загружен. Сверьте калибровки и высоты перед подключением.")

    def _save_profile(self):
        if self.profile_path is None:
            return False
        try:
            self._write_profile(self.current_profile())
        except (OSError, ValueError) as error:
            self._profile_error = "Не удалось сохранить профиль"
            self.profile_hint.setText(self._profile_error)
            self.status.setText(f"Не удалось сохранить настройки: {error}")
            return False
        return True

    def _save_profile_button(self):
        if self._save_profile():
            self.status.setText("Рабочий профиль сохранён.")

    def _submit(self, operation, on_complete, *, stopping=False):
        if self.pending is not None and not stopping:
            return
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
            self.serial_log.appendPlainText(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f"  {direction}  {line}")
        completed = self.pending is not None and self.pending.done()
        self._update_trial_steps()
        if not completed:
            return
        future, complete = self.pending, self.on_complete
        self.pending = self.on_complete = None
        connection = self.connect_cancel
        self.connect_cancel = None
        try:
            result = future.result()
        except Exception as error:
            if connection is not None and connection.is_set():
                self.status.setText("Подключение отменено.")
            elif self.disconnecting:
                self._disconnected(None)
            elif self.arm is not None and (self.arm.faulted or self.arm.transport.faulted or self.arm.transport.closed):
                reason = f"{error}." if isinstance(error, JointSearchError) else f"Ошибка связи: {error}."
                self._disconnect(reason=reason)
            elif (complete == self._game_advanced and self.game is not None
                  and self.game.controller is None and self.game.game.turn == self.game.settings.robot_color):
                # The human move is already on the board when the engine fails.
                self.game_panel.render(self.game, GameState.THINKING)
                self.status.setText(f"Нет ответа соперника. Можно повторить запрос. {error}")
            else:
                self.status.setText(f"Ошибка: {error}")
                if self.home_dialog.isVisible():
                    QMessageBox.warning(self.home_dialog, "Подстройка", str(error))
        else:
            if connection is not None and connection.is_set():
                self.arm = result
                self._disconnect(reason="Подключение отменено.")
            else:
                complete(result)
                if self.arm is not None and (self.arm.faulted or self.arm.transport.faulted) and not self.disconnecting:
                    self._disconnect(reason="Связь с Arduino потеряна.")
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
            f"Диапазон Z от {config.lower_z:g} до {config.upper_z:g} мм. Верхний датчик задаёт ноль. "
            "Проверьте нижний предел и все рабочие высоты перед первым ходом. "
            "Пересчёт старого профиля предполагает совпадение прежней верхней точки с датчиком.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if confirmed != QMessageBox.StandardButton.Ok or (not self.calibration and not self._may_replace_marks()):
            return

        cancel = self.connect_cancel = Event()

        def connect_arm():
            def trace(direction, line):
                self.trace_events.put((direction, line))

            transport = SerialTransport.open(config, write_timeout=min(1, config.timeout), trace=trace, cancel=cancel)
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
        self.training_motors.amount.setValue(1)
        self.board_motors.amount.setValue(1)
        arm.home_edges = (self.shoulder_edges, self.elbow_edges)
        self.jog_branch.setCurrentIndex(0)
        if self.calibration is None and self.anchors:
            self._clear_marks()
            self._mark_history.clear()
            self._map_dirty = False
            self.map_path = self._saved_map_path
        self.config = replace(self.config, port=arm.config.port)
        self._save_profile()
        if getattr(arm.transport, "full_home", False):
            self.status.setText("Выберите способ выставления референса. Проверьте датчики во вкладке «Сериал».")
            return
        self.status.setText(f"Выставьте руку вручную в референс ({describe_point(arm.config.reference)} мм), "
                            "затем подтвердите позу.")

    def _open_home_options(self):
        def mode(edges):
            return "обучен" if edges else "центр флажка"
        self.edge_summary.setText(f"X · локоть — {mode(self.elbow_edges)}\nY · плечо — {mode(self.shoulder_edges)}")
        self.home_dialog.open()

    def _clear_training(self):
        if not self.clear_training.isEnabled():
            return
        if QMessageBox.question(self, "Сбросить обучение?", "Обе оси будут искать середину флажка. Карта останется.",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        if not self.arm or self.arm.ready or self.pending is not None:
            return
        self.shoulder_edges = self.elbow_edges = None
        self.arm.home_edges = (None, None)
        self.home_dialog.accept()
        self._save_profile()
        self._refresh()

    def _rehome(self):
        arm = self.arm
        if not arm or not arm.ready or not self.rehome.isEnabled():
            return
        details = {
            "ZXY": "С высоты −1 мм рука найдёт верх Z, затем локоть (±16°) и плечо (±14°).",
            "XY": "Рука вернётся на известную высоту Z = 0 и найдёт локоть (±16°) и плечо (±14°).",
            "Y": "Рука вернётся в референс и найдёт только плечо (±14°).",
            "": "Рука вернётся в заданный ноль по координатам без поиска датчиков.",
        }[arm.reference_axes]
        if QMessageBox.question(
                self, arm.repeat_label(),
                f"Освободите захват и дугу движения. {details} "
                "Замеры доски сохранятся. Стоп — Esc. Начать?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        if self.arm is not arm or self.pending is not None or not self.rehome.isEnabled():
            return
        speed = self.speed.value()
        self.status.setText(f"{arm.repeat_label()}. Стоп — Esc.")
        self._submit(lambda: arm.rehome(speed=speed),
                     lambda _: self.status.setText("Рука в референсе. Замеры доски сохранены."))

    def _joint_home(self, with_z, *, teach=False):
        arm = self.arm
        button = self.home_all if with_z else self.home_pair
        if not arm or arm.ready or not button.isEnabled():
            return
        if teach and not self.teach_pair.isEnabled():
            return
        self.home_dialog.accept()
        z = ("Установите Z на 0,5–1,5 мм ниже точки срабатывания. Вилка свободна. "
             "Проверьте запас 2 мм вверх до упора. Верхний датчик задаст Z = 0."
             if with_z else "Вручную установите Z в верхний ноль. Поиска Z не будет.")
        answer = QMessageBox.question(
            self, "Обучение X и Y" if teach else "Референс всех осей" if with_z else "Центрирование суставов",
            ("Вручную выставьте точный ноль локтя и плеча. Поиск измерит оба края каждого "
             "флажка и сохранит исходную позу как ноль X и Y.\n\n" if teach else
             "Обученные оси поставьте в пределах ±2° от сохранённого нуля, остальные — по центру флажка (±4°).\n\n") +
            f"{z}\n\nПроверьте перекрытие обеих вилок, питание и свободный ход всей руки. "
            "Локоть отклонится до 16°, плечо до 14° в каждую сторону. "
            "Подстрахуйте Z. При остановке удержание снимается. Стоп — Esc.\n\nНачать движение?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if (answer != QMessageBox.StandardButton.Yes or self.arm is not arm or arm.ready
                or self.pending is not None or not button.isEnabled()):
            return

        def finished(result):
            shoulder, elbow = result
            if teach:
                self.shoulder_edges, self.elbow_edges = result
                arm.home_edges = result
                saved = self.profile_path is not None
                if saved and not self._save_profile():
                    return
                self.status.setText("Обучение X и Y сохранено в профиле." if saved else "X и Y обучены на этот сеанс.")
                return
            self.status.setText(f"Референс задан. Зоны срабатывания плеча {sum(shoulder)/40:.2f}°, "
                                f"локтя {sum(elbow)*360*16*33/(3200*62*62):.2f}°. "
                                "Проверьте высоты и крайние клетки перед игрой.")

        self.status.setText("Поиск по датчикам. Стоп — Esc.")
        self._submit(lambda: arm.initialize(reference_confirmed=True, shoulder_scan=True, center=True,
                                            pair=True, with_z=with_z, teach_pair=teach), finished)

    def _optical_home(self, teach, *, center=False):
        arm = self.arm
        edges = None if teach or center else self.shoulder_edges
        button = self.center_shoulder if center else self.teach_shoulder if teach else self.home_shoulder
        if arm is None or arm.ready or not button.isEnabled():
            return
        self.home_dialog.accept()
        pose = ("Выставьте точный ноль плеча. Этот замер заменит прежнее обучение."
                if teach else "Поставьте плечо в пределах ±2° от нуля.")
        if center:
            pose = ("Поставьте флажок примерно по центру вилки (±4°). Середина двух краёв станет нулём. "
                    "Прежнее обучение сохранится. Перед игрой проверьте карту доски.")
        answer = QMessageBox.question(
            self, "Центр флажка" if center else "Обучение плеча" if teach else "Поиск нуля плеча",
            f"{pose} Вилку Y− должен перекрывать сам флажок.\n\n"
            "Локоть выпрямлен, Z вручную в референсе и подстрахована. "
            "Проверьте питание моторов и свободный ход всей руки до 14° в каждую сторону от старта. "
            "При ошибке удержание снимается. Стоп — Esc.\n\nНачать движение?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if (answer != QMessageBox.StandardButton.Yes or self.arm is not arm or arm.ready
                or self.pending is not None or not button.isEnabled()):
            return

        def finished(measured):
            width = sum(measured) / 40
            if center:
                correction = (sum(measured) // 2 - measured[0]) / 40
                self.status.setText(f"Ноль по центру флажка. Поворот {correction:+.3f}°, зона {width:.2f}°. "
                                    "Проверьте карту на крайних клетках перед игрой.")
                return
            if teach:
                self.shoulder_edges = measured
                arm.home_edges = (measured, self.elbow_edges)
                if self.profile_path is not None and not self._save_profile():
                    return
            delta = measured[1] - measured[0]
            if edges:
                delta -= edges[1] - edges[0]
            label = "Смещение центра" if teach else "Поправка плеча"
            saved = " Только в этой сессии." if teach and self.profile_path is None else ""
            self.status.setText(f"Референс задан. Зона Y− {width:.2f}°. {label} {delta/80:+.3f}°.{saved}")

        self.status.setText("Плечо ищет оба края флажка. Стоп — Esc.")
        self._submit(lambda: arm.initialize(reference_confirmed=True, shoulder_scan=True,
                                            edges=edges, center=center), finished)

    def _initialize(self):
        self.home_dialog.accept()
        arm = self.arm
        self.status.setText("Установка референса…")
        self._submit(lambda: arm.initialize(reference_confirmed=True), self._motion_ready)

    def _motion_ready(self, _):
        self.status.setText("Рука готова. Первый шаг из вытянутой позы — X− в колонке «0,5 мм».")

    def _trim_motor(self, panel, axis, direction):
        arm = self.arm
        if not arm or not panel.isEnabled() or self.pending is not None or self.game is not None:
            return
        count = panel.amount.value() * direction
        if not arm.ready and arm.trim_origin is None:
            answer = QMessageBox.question(
                self.home_dialog, "Включить удержание и сделать шаг?",
                f"Мотор {axis} · {count:+d} микрошагов. Сначала вручную поставьте руку почти в ноль. "
                "До референса абсолютная позиция неизвестна. Освободите путь. "
                "Допуск подстройки ±64 микрошагов на мотор. Z вверх — только по одному. "
                "Мотор Y влияет и на локоть. После подстройки сразу выберите обучение. "
                "Закрытие окна сохранит удержание. Стоп — Esc.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if (answer != QMessageBox.StandardButton.Yes or self.arm is not arm or
                    self.pending is not None or not panel.isEnabled()):
                return

        def done(levels):
            self._show_sensors(levels)
            suffix = "Можно записать клетку." if arm.ready else "Удержание включено. Можно обучать."
            self.status.setText(f"Мотор {axis} · {count:+d} микрошагов. {suffix}")

        self._submit(lambda: arm.trim_motor(axis, count), done)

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

    def _record_wait(self):
        point = self.arm.position
        self._set_wait((point.x, point.y, point.z), self.arm.branch)

    def _set_wait(self, xyz, branch):
        try:
            self.config = replace(self.config, wait_xyz=xyz, wait_branch=branch)
            if self.arm is not None:
                self.arm.config = replace(self.arm.config, wait_xyz=xyz, wait_branch=branch)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.trial_steps.setRowCount(0)
        self._refresh()
        self.status.setText(self.wait_label.text())
        self._save_profile()

    def _goto_wait(self):
        arm, speed = self.arm, self.speed.value()
        target, branch = Point(*arm.config.wait_xyz), arm.config.wait_branch
        self._submit(lambda: arm.move_to(target, speed=speed, target_branch=branch),
                     lambda _: self.status.setText("Рука в точке ожидания."))

    def _park_arm(self):
        arm, speed = self.arm, self.speed.value()

        self._submit(lambda: arm.move_to(arm.config.reference, speed=speed),
                     lambda _: self.status.setText("Рука в исходной точке."))

    def _apply_angles(self):
        angles = {key: None if field.value() == -1 else field.value() for key, field in self.angles.items()}
        try:
            self.config = replace(self.config, **angles)
        except ValueError as error:
            for key, field in self.angles.items():
                with QSignalBlocker(field):
                    value = getattr(self.config, key)
                    field.setValue(-1 if value is None else value)
            self.status.setText(str(error))
            return
        if self.arm is not None:
            self.arm.config = replace(self.arm.config, **angles)
        self.trial_steps.setRowCount(0)
        self._save_profile()
        self._refresh()

    def _show_piece_z(self):
        symbol = self.piece_type.currentData()
        pick, drop = self.config.piece_z(chess.Piece.from_symbol(symbol))
        self.piece_hint.setText(f"{PIECE_NAMES[symbol]} · захват Z={pick:g} мм · отпускание Z={drop:g} мм")

    def _record_piece_z(self, field):
        symbol = self.piece_type.currentData()
        here = self.arm.position
        z = here.z
        context = ""
        if self.local_z.isChecked():
            if not self.calibration:
                self.status.setText("Сначала запишите минимум три клетки для карты XYZ.")
                return
            # Use the actual tool XY, never a stale selection in the board view.
            distances = sorted((hypot(here.x - p["x"], here.y - p["y"]), cell)
                               for cell, p in self.report["cells"].items())
            distance, cell = distances[0]
            if distance > distances[1][0] / 3:
                self.status.setText("Для записи Z подведите захват к центру клетки на карте XYZ.")
                return
            delta = self.calibration.z_offset(chess.parse_square(cell))
            z = round(z - delta, 4)
            context = f" Замер над {cell}, база {self.calibration.z_reference} · Z {z:g} мм."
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
        self._apply_heights(settings, f"Z фигуры «{PIECE_NAMES[symbol]}» записана.{context}")

    def _record_slot(self):
        arm = self.arm
        name, ok = QInputDialog.getText(self, "Записать слот", "Имя слота")
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self.config.slots and QMessageBox.question(
            self, "Обновить слот", f"Обновить XY слота «{name}»?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        if self.arm is not arm or arm is None or self.pending is not None:
            return
        position = arm.position
        slots = self.config.slots | {name: (position.x, position.y)}
        try:
            self.config = replace(self.config, slots=slots)
            self.arm.config = replace(self.arm.config, slots=slots)
        except ValueError as error:
            self.status.setText(str(error))
            return
        self._save_profile()
        self.status.setText(f"Слот «{name}» записан.")
        self.trial_steps.setRowCount(0)
        self._refresh()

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
        self.serial_input.remember(line)
        default_speed = self.speed.value()
        if line == "M119":
            if self.sensor_read.isEnabled():
                self.serial_input.clear()
                self._read_sensors(False)
            else:
                self.status.setText(self.sensor_hint.text())
            return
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
                if not values or not all(isfinite(x) for x in values.values()):
                    raise ValueError("Укажите хотя бы одну конечную координату X, Y или Z")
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
                arm.verify_position()
                return ("Расчётная позиция Arduino совпадает с программой. Физическое положение не измеряется."
                        if arm.ready else "Референс в приложении ещё не задан. Ответ Arduino в журнале.")
            elif command == "G4":
                if len(args) != 1 or not args[0].startswith("T"):
                    raise ValueError("Укажите длительность паузы в секундах, например G4 T0.5")
                seconds = float(args[0][1:])
                if not 0 <= seconds < min(2147483, arm.config.timeout - 0.1):
                    raise ValueError("Пауза должна быть короче тайм-аута Arduino")
                arm.transport.command(f"G4 T{seconds:.3f}")
            elif line in ("M106", "M107"):
                arm.transport.command(line)
            else:
                raise ValueError("Доступны G0/G1, G4, M3/M5, M106/M107, M114/M115/M119, M400 и M18. Референс задаётся в окне.")

        self.serial_input.clear()
        self._submit(send, lambda message: self.status.setText(message or "Команда подтверждена."))

    def _disconnect(self, checked=False, *, reason=""):
        if self.connect_cancel is not None:
            self.connect_cancel.set()
            self.status.setText("Отмена подключения…")
            return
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

        self._submit(stop, lambda _: self._disconnected(reason), stopping=True)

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
        self.board_map.tips.clear()
        self.board_map.unreachable.clear()
        self.board_map.caution.clear()
        self.table.setRowCount(0)
        self.routes.clear()
        self.trial_steps.setRowCount(0)

    def _clear_marks(self):
        self.anchors.clear()
        self._teach_cell = None
        self.local_xy.setChecked(False)
        self.local_z.setChecked(False)
        self._clear_report()

    def _remember_marks(self, previous_mode=None):
        self._mark_history = self._mark_history[-63:]
        mode = (self.local_xy.isChecked(), self.local_z.isChecked()) if previous_mode is None else previous_mode
        self._mark_history.append((dict(self.anchors), self.map_path, self.calibration, self._map_dirty,
                                   mode, self._teach_cell))
        self._map_dirty = True
        self.map_path = ""

    def _may_replace_marks(self):
        if not self._map_dirty or not self.anchors:
            return True
        return QMessageBox.question(
            self, "Сбросить замеры?", "Несохранённые координаты опорных клеток будут потеряны.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Ok

    def _undo_mark(self):
        if not self._mark_history:
            return
        self._clear_marks()
        (self.anchors, self.map_path, calibration, self._map_dirty,
         mode, self._teach_cell) = self._mark_history.pop()
        self.local_xy.setChecked(mode[0])
        self.local_z.setChecked(mode[1])
        if calibration:
            self._show_report(calibration, select_tab=False)
        self.status.setText("Восстановлены предыдущие замеры.")
        self._refresh()

    def _new_map(self):
        self._remember_marks()
        self._clear_marks()
        self.tabs.setCurrentWidget(self.map_page)
        self.local_xy.setChecked(True)
        self.local_z.setChecked(True)
        self.status.setText("Карта XYZ. Первая клетка задаёт базу Z. На всех клетках выставляйте одинаковый зазор.")
        self._refresh()

    def _change_fit(self, checked):
        if self.sender() is self.local_z:
            previous = (self.local_xy.isChecked(), not checked)
            if checked:
                self.local_xy.setChecked(True)
        else:
            previous = (not checked, self.local_z.isChecked())
            if not checked:
                self.local_z.setChecked(False)
        if self.anchors:
            self._remember_marks(previous_mode=previous)
            self._recalculate("Режим изменён.")
        else:
            self._refresh()

    def _remove_mark(self):
        cell = self._teach_cell
        if cell in self.anchors:
            self._remember_marks()
            del self.anchors[cell]
            self._recalculate(f"Замер {cell} удалён.")

    def _mark(self, cell):
        self._remember_marks()
        self.anchors[cell] = self.arm.position
        self._teach_cell = cell
        self._recalculate(f"Точка {cell} записана.")

    def _calculate(self):
        self._recalculate("", select_tab=True)

    def _recalculate(self, message, *, select_tab=False):
        self._clear_report()
        if len(self.anchors) < 3:
            self.status.setText(f"{message} Замеров {len(self.anchors)} из 3 необходимых.")
            self._refresh()
            return
        try:
            calibration = BoardCalibration.fit(self.anchors, local_xy=self.local_xy.isChecked(),
                                               local_z=self.local_z.isChecked())
            self._show_report(calibration, select_tab=select_tab)
        except ValueError as error:
            self.status.setText(f"{message} Ошибка калибровки: {error}".strip())
            self._refresh()
            return
        fit = self.report["fit"]
        worst = fit["worst"]
        issues = self.report["checks"]["issues"]
        warning = f"Проблемы в «Траекториях»: {len(issues)}. " if issues else ""
        self.status.setText(f"{message} Карта по {len(self.anchors)} замерам. {warning}".lstrip() + (
            f"Отклонения от общей сетки XY до поправок. СКО {fit['rms_xy_mm']:.2f} мм, "
            f"максимум {worst} — {fit['deviation_xy_mm'][worst]:.2f} мм."
            if len(self.anchors) > 3 else "Для оценки точности сверьте ещё одну клетку."))
        self._refresh()

    def _show_report(self, calibration, *, select_tab=True):
        selected = self._teach_cell
        self.report = build_report(calibration, self.config)
        self.local_xy.setChecked(calibration.local_xy)
        self.local_z.setChecked(calibration.local_z)
        self.table.setColumnHidden(5, not calibration.local_z)
        self.calibration = calibration
        self.trial_steps.setRowCount(0)
        cells = self.report["cells"]
        self.table.setRowCount(len(cells))
        self.board_map.unreachable.clear()
        self.board_map.caution.clear()
        for row, (name, point) in enumerate(cells.items()):
            detail = self.report["diagnostics"][name]
            self.board_map.tips[row] = f"{name}   {describe_point(Point(**point))} мм"
            if calibration.local_z:
                delta = calibration.z_offset(row)
                self.table.setItem(row, 5, QTableWidgetItem(f"{delta:+.3f}"))
                self.board_map.tips[row] += f" · ΔZ {delta:+.3f} мм"
            if detail["issues"]:
                self.board_map.unreachable.add(row)
            elif detail["blocked_transfers"]:
                self.board_map.caution.add(row)
            for col, value in enumerate((name, *(f"{point[axis]:.3f}" for axis in "xyz"))):
                self.table.setItem(row, col, QTableWidgetItem(value))
            deviation = self.report["fit"]["deviation_xy_mm"].get(name)
            if deviation is not None:
                self.board_map.tips[row] += f" · Δ XY {deviation:.2f} мм"
            self.table.setItem(row, 4, QTableWidgetItem("—" if deviation is None else f"{deviation:.2f}"))
        if selected:
            self.table.selectRow(chess.parse_square(selected))
        summary = []
        print_checks(self.report, summary.append, issue_limit=None)
        self.routes.setPlainText("\n".join(summary))
        if select_tab:
            self.tabs.setCurrentWidget(self.routes if self.report["checks"]["issues"] else self.map_page)

    def _read_map(self, path, *, remember=True):
        try:
            calibration = BoardCalibration.from_file(path, for_hardware=True, config=self.config)
            if remember and not self._may_replace_marks():
                return
            self._show_report(calibration)
        except (OSError, ValueError) as error:
            self.status.setText(f"Не удалось открыть карту: {error}")
            return
        self._mark_history.clear()
        self._map_dirty = False
        self.map_path = self._saved_map_path = str(path)
        self.anchors = calibration.anchors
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
        cell = self._selected_cell()
        if cell is None or self.arm is None or not self.goto_button.isEnabled():
            return
        target = Point(**self.report["cells"][cell])
        arm, speed = self.arm, self.speed.value()
        keep_z = self.keep_cell_z.isChecked()
        direct = self.direct_xyz.isChecked()

        def move():
            if direct:
                return arm.jog(target, speed=speed)
            if keep_z:
                return arm.move_above(target, speed=speed, keep_z=True)
            return arm.move_to(target, speed=speed)

        self._submit(move, lambda point: self.status.setText(f"Захват над {cell} · Z {point.z:g} мм."))

    def _save(self):
        suggested = PROJECT / "data" / "scara-board.json"
        if suggested.exists():
            suggested = suggested.with_name(f"scara-board-{datetime.now():%Y-%m-%d-%H%M%S}.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить карту", str(suggested), "JSON (*.json)",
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
            self.map_path = self._saved_map_path = str(output)
            self._map_dirty = False
            self._mark_history.clear()
            self._save_profile()
            self._refresh()
            self.status.setText(f"Карта сохранена: {output}")

    def _start_game(self):
        arm = self.arm
        try:
            settings = self.game_panel.settings()
            confirm_moves = self.game_panel.confirm_moves.isChecked()
            if settings.uses_camera:
                self.camera.ensure_ready()
            if settings.uses_arm:
                if arm is None or not arm.ready:
                    raise ValueError("Подключите реальную руку и подтвердите исходную позу")
                if self.calibration is None:
                    raise ValueError("Откройте или рассчитайте карту реальной руки")
                mode = ("Каждый ответ нужно подтвердить отдельно." if confirm_moves else
                        "Рука начнёт ответ автоматически после распознавания хода или стартовой позиции.")
                if not settings.uses_camera:
                    mode = ("Камера отключена. Сначала переставьте свою фигуру на доске. " +
                            (mode if confirm_moves else "Рука ответит сразу после второго щелчка, отправки текста или старта за белых."))
                mode += "\n" + self.wait_label.text()
                answer = QMessageBox.question(
                    self, "Начать физическую партию?",
                    f"{mode}\nСкорость {arm.config.speed:g} мм/с. Проверьте референс, карту и высоты. "
                    "Освободите слоты для снятых фигур, проверьте резерв и уберите руки из рабочей зоны.",
                    QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Ok or self.arm is not arm or self.pending is not None:
                    return
                arm.config = replace(arm.config, board_calibration=self.calibration)
            self.camera.stop_preview()
        except (ValueError, OSError) as error:
            self.status.setText(str(error))
            return
        self._save_profile()
        self.status.setText("Подготовка партии…")
        camera = self.camera.settings
        self._submit(lambda: WorkbenchGame(settings, camera, arm, confirm_moves=confirm_moves), self._game_started)

    def _game_started(self, game):
        self.game = game
        if game.game.outcome is not None:
            self._game_advanced(GameState.FINISHED)
            return
        self.game_panel.render(game, GameState.WAIT_HUMAN)
        self.status.setText("Партия начата.")
        if not game.settings.uses_camera and game.game.turn == game.settings.robot_color and not self.closing:
            self._play_turn(None)

    def _play_turn(self, move):
        game = self.game
        if game is None or self.pending is not None or self.game_closing:
            return
        if not game.settings.uses_camera and not move and game.game.turn != game.settings.robot_color:
            self.status.setText("Выберите фигуру и клетку на доске или введите ход.")
            return
        self.status.setText("Обработка хода…")
        approve = game.controller is not None and game.controller.state in (
            GameState.AWAIT_APPROVAL, GameState.AWAIT_MANUAL,
        )
        self._submit(lambda: game.advance(move, approve_robot=approve), self._game_advanced)

    def _automatic_turn(self):
        game = self.game
        if self.closing or self.game_closing or self.pending is not None or game is None or not game.settings.uses_camera:
            return
        if self.game_panel.auto.isChecked() and not self.game_panel.candidates.isVisibleTo(self.game_panel):
            if game.controller.state in (GameState.WAIT_HUMAN, GameState.VERIFY_ROBOT):
                self._play_turn(None)

    def _game_advanced(self, state):
        self.game_panel.render(self.game, state)
        status = {GameState.FINISHED: "Партия завершена.", GameState.ERROR: "Партия остановлена. Ошибка на вкладке «Игра»."}
        status[GameState.AWAIT_APPROVAL] = "Ответ рассчитан. Проверьте доску и подтвердите ход на вкладке «Игра»."
        status[GameState.AWAIT_MANUAL] = "Рука не запущена. Выполните ответ вручную и проверьте его камерой."
        if not self.game.settings.uses_camera and self.game.settings.uses_arm:
            status[GameState.AWAIT_MANUAL] = "Выполните ответ вручную и подтвердите перестановку."
            status[GameState.WAIT_HUMAN] = "Ваш ход. Переставьте фигуру, уберите руки и укажите ход мышкой или текстом."
        self.status.setText(status.get(state, "Действие завершено. Подробности на вкладке «Игра»."))

    def _finish_game(self):
        if self.game is None:
            return
        if self.pending is not None:
            self.game_closing = True
            if self.game.settings.uses_arm:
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
            if self.arm is not None or self.connect_cancel is not None:
                self._disconnect()
            else:
                self._finish_game()
            return
        if (self._map_dirty and self.anchors) or self.camera.dirty:
            choice = QMessageBox.question(
                self, "Закрыть программу?", "Несохранённые замеры руки или правки камеры будут потеряны.",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
            )
            if choice != QMessageBox.StandardButton.Ok:
                self.closing = False
                self._refresh()
                event.ignore()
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
