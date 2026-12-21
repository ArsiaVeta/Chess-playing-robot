"""Dialogs and panels for hardware and game settings."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import chess
import chess.pgn
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QGroupBox, QHeaderView, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from src.chess_core.engine import EngineConfig
from src.controller.game_controller import GameState
from src.robot.scara_config import FIRMWARE_Z_MIN, PieceHeights
from src.robot.workbench_settings import GameSettings
from src.robot.workbench_ui import BoardView


PIECE_NAMES = dict(zip("pnbrqk", ("Пешка", "Конь", "Слон", "Ладья", "Ферзь", "Король")))


def attach_button(layout, label, callback):
    button = QPushButton(label)
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button


class HeightFields(QWidget):
    def __init__(self, config, current_z=None):
        super().__init__()
        layout = QHBoxLayout(self)
        coordinate = QGroupBox("Ход и рабочие высоты")
        layout.addWidget(coordinate, 4)
        left = QVBoxLayout(coordinate)
        hint = QLabel("Верхний датчик   •   Z = 0 мм\nZ+ поднимает руку, Z− опускает.")
        hint.setWordWrap(True)
        left.addWidget(hint)
        form = QFormLayout()
        self.current_buttons = []
        self.fields = {}
        self.config = config
        for key, title, value in (
            ("min_z", "Нижний предел", config.lower_z),
            ("travel_z", "Z переноса", config.travel_z),
            ("grip_z", "Общая Z захвата", config.grip_z),
            ("release_z", "Общая Z отпускания", config.release_z),
            ("clearance", "Запас над фигурами", config.clearance),
        ):
            field = QDoubleSpinBox()
            field.setDecimals(3)
            limits = (0, 100) if key == "clearance" else (FIRMWARE_Z_MIN, -0.001 if key == "min_z" else 0)
            field.setRange(*limits)
            field.setSuffix(" мм")
            field.setValue(value)
            self.fields[key] = field
            row = QHBoxLayout()
            row.addWidget(field)
            if key != "clearance":
                button = attach_button(row, "Из Z", lambda checked=False, spin=field: spin.setValue(self.current_z))
                button.setToolTip("Скопировать текущую координату руки")
                self.current_buttons.append(button)
            form.addRow(title, row)
        left.addLayout(form)
        self.current = QLabel()
        left.addWidget(self.current)
        self.set_current(current_z)
        self.rehome = QCheckBox("Искать референс после хода")
        self.rehome.setChecked(config.rehome_after_move)
        left.addWidget(self.rehome)
        hint = QLabel("Рука повторит режим подключения без поиска Z. При ручном режиме просто вернётся в ноль. "
                      "Точка ожидания не используется. Освободите дугу поиска.")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        left.addWidget(hint)
        left.addStretch()
        order = QLabel("Захват ≤ отпускание < перенос ≤ 0.\nНижний предел задайте по измеренному ходу с запасом до упора.")
        order.setWordWrap(True)
        left.addWidget(order)
        pieces = QGroupBox("Высоты фигур")
        layout.addWidget(pieces, 5)
        right = QVBoxLayout(pieces)
        note = QLabel("Все значения в мм. Оставьте ячейку пустой, чтобы использовать общую высоту захвата или отпускания.")
        note.setWordWrap(True)
        right.addWidget(note)
        self.pieces = QTableWidget(6, 3)
        self.pieces.setVerticalHeaderLabels(tuple(PIECE_NAMES.values()))
        self.pieces.setHorizontalHeaderLabels(("Высота, мм", "Z захвата, мм", "Z отпускания, мм"))
        self.pieces.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.pieces.setMinimumHeight(232)
        for row, key in enumerate(PIECE_NAMES):
            profile = config.piece_heights.get(key, PieceHeights())
            for col, value in enumerate((profile.height, profile.grip_z, profile.release_z)):
                self.pieces.setItem(row, col, QTableWidgetItem("" if value is None else str(value)))
        right.addWidget(self.pieces)

    def set_current(self, z):
        self.current_z = z
        self.current.setText("Текущая Z недоступна до референса" if z is None else f"Текущая Z   {z:g} мм")
        for button in self.current_buttons:
            button.setEnabled(z is not None)

    def values(self):
        result = {key: field.value() for key, field in self.fields.items()}
        if self.current_z is not None and not result["min_z"] <= self.current_z <= 0:
            raise ValueError("Текущая Z выходит за новый предел. Сначала поднимите руку.")
        pieces = {}
        for row, key in enumerate(PIECE_NAMES):
            text = [self.pieces.item(row, col).text().strip() for col in range(3)]
            if any(text):
                pieces[key] = PieceHeights(*(float(value.replace(",", ".")) if value else None for value in text))
        return result | {"rehome_after_move": self.rehome.isChecked(), "z_positive_up": True, "max_z": 0.0, "piece_heights": pieces}


class ArmSettings(QWidget):
    def __init__(self, config, parent):
        super().__init__(parent)
        self.config = config
        layout = QVBoxLayout(self)
        self.tabs = tabs = QTabWidget()
        layout.addWidget(tabs)
        geometry = QWidget()
        form = QFormLayout(geometry)
        self.fields = {}
        for key, label, low, high, value in (
            ("link1", "Длина первого звена, мм", 0.001, 9999, config.link1),
            ("link2", "Длина второго звена, мм", 0.001, 9999, config.link2),
            ("speed", "Скорость в игре, мм/с", 5, 250, config.speed),
            ("baudrate", "Скорость USB, бод", 300, 250000, config.baudrate),
            ("timeout", "Тайм-аут Arduino, с", 0.1, 180, config.timeout),
        ):
            field = QSpinBox() if key == "baudrate" else QDoubleSpinBox()
            if isinstance(field, QDoubleSpinBox):
                field.setDecimals(3)
            field.setRange(low, high)
            field.setValue(value)
            self.fields[key] = field
            form.addRow(label, field)
        geometry_hint = QLabel("Приложение передаёт длины звеньев в Arduino при подтверждении референса.")
        geometry_hint.setWordWrap(True)
        form.addRow(geometry_hint)
        tabs.addTab(geometry, "Рабочая область")

        self.heights = HeightFields(config)
        tabs.insertTab(0, self.heights, "Ось Z и фигуры")
        tabs.setCurrentIndex(0)

        slots = QWidget()
        slot_layout = QVBoxLayout(slots)
        slot_layout.addWidget(QLabel("Пустой резерв означает место для снятой фигуры. Q — белый ферзь, q — чёрный."))
        self.slots = QTableWidget(0, 4)
        self.slots.setHorizontalHeaderLabels(("Имя слота", "X, мм", "Y, мм", "Резерв"))
        self.slots.horizontalHeader().setStretchLastSection(True)
        for name, (x, y) in config.slots.items():
            row = self.slots.rowCount()
            self.slots.insertRow(row)
            for col, value in enumerate((name, x, y, config.reserve.get(name, ""))):
                self.slots.setItem(row, col, QTableWidgetItem(str(value)))
        slot_layout.addWidget(self.slots)
        actions = QHBoxLayout()
        attach_button(actions, "Добавить слот", lambda: self.slots.insertRow(self.slots.rowCount()))
        attach_button(actions, "Удалить слот", self._remove_slot)
        actions.addStretch()
        slot_layout.addLayout(actions)
        tabs.addTab(slots, "Слоты и резерв")

        mechanics = QWidget()
        mechanics_layout = QVBoxLayout(mechanics)
        limits_form = QFormLayout()
        self.joint_fields = {}
        for key, label in (("shoulder_limits", "Первое плечо, °"), ("elbow_limits", "Локоть, °")):
            row = QHBoxLayout()
            bounds = getattr(config, key) or (None, None)
            fields = []
            for value, placeholder in zip(bounds, ("Минимум", "Максимум")):
                field = QLineEdit("" if value is None else str(value))
                field.setPlaceholderText(placeholder)
                field.setAccessibleName(f"{label} {placeholder.lower()}")
                row.addWidget(field)
                fields.append(field)
            self.joint_fields[key] = fields
            limits_form.addRow(label, row)
        mechanics_layout.addLayout(limits_form)
        hint = QLabel("Углы отсчитываются от вытянутой позы. Заполните обе границы или оставьте обе пустыми.")
        hint.setWordWrap(True)
        mechanics_layout.addWidget(hint)
        self.posts = QTableWidget(0, 5)
        self.posts.setHorizontalHeaderLabels(("Имя стойки", "X, мм", "Y, мм", "Радиус с запасом, мм", "Звенья"))
        self.posts.horizontalHeader().setStretchLastSection(True)
        for name, post in config.posts.items():
            self._add_post((name, *post[:3]), post[3] if len(post) == 4 else "both")
        mechanics_layout.addWidget(self.posts)
        post_actions = QHBoxLayout()
        attach_button(post_actions, "Добавить стойку", lambda: self._add_post())
        attach_button(post_actions, "Удалить стойку", lambda: self._remove_row(self.posts))
        post_actions.addStretch()
        mechanics_layout.addLayout(post_actions)
        tabs.addTab(mechanics, "Пределы и стойки")

        bar = QHBoxLayout()
        self.error = QLabel()
        self.error.setWordWrap(True)
        bar.addWidget(self.error, 1)
        self.reset = QPushButton("Отменить правки")
        bar.addWidget(self.reset)
        self.apply = QPushButton("Применить и сохранить")
        self.apply.setProperty("role", "primary")
        bar.addWidget(self.apply)
        layout.addLayout(bar)

    def _remove_slot(self):
        self._remove_row(self.slots)

    def _add_post(self, values=(), scope="both"):
        row = self.posts.rowCount()
        self.posts.insertRow(row)
        for col, value in enumerate(values):
            self.posts.setItem(row, col, QTableWidgetItem(str(value)))
        links = QComboBox()
        for label, key in (("Оба", "both"), ("Первое", "first"), ("Второе", "second")):
            links.addItem(label, key)
        links.setCurrentIndex(links.findData(scope))
        self.posts.setCellWidget(row, 4, links)

    @staticmethod
    def _remove_row(table):
        if table.currentRow() >= 0:
            table.removeRow(table.currentRow())

    @staticmethod
    def _text(table, row, col):
        item = table.item(row, col)
        return item.text().strip() if item is not None else ""

    @staticmethod
    def _float(text):
        return float(text.replace(",", "."))

    def values(self):
        slots, reserve = {}, {}
        for row in range(self.slots.rowCount()):
            name, x, y, symbol = [self._text(self.slots, row, col) for col in range(4)]
            if not any((name, x, y, symbol)):
                continue
            if not name or name in slots:
                raise ValueError("У слотов должны быть разные непустые имена")
            slots[name] = self._float(x), self._float(y)
            if symbol:
                reserve[name] = symbol
        limits = {}
        for key, fields in self.joint_fields.items():
            values = [field.text().strip() for field in fields]
            if any(values) and not all(values):
                raise ValueError("Для каждого сустава задайте обе границы угла.")
            limits[key] = tuple(map(self._float, values)) if all(values) else None
        posts = {}
        for row in range(self.posts.rowCount()):
            name, x, y, radius = [self._text(self.posts, row, col) for col in range(4)]
            if not any((name, x, y, radius)):
                continue
            if not all((name, x, y, radius)) or name in posts:
                raise ValueError("Введите уникальное имя стойки, X, Y и радиус с запасом.")
            dimensions = tuple(map(self._float, (x, y, radius)))
            scope = self.posts.cellWidget(row, 4).currentData()
            posts[name] = dimensions if scope == "both" else (*dimensions, scope)
        return replace(self.config, **{key: field.value() for key, field in self.fields.items()},
                              slots=slots, reserve=reserve, posts=posts, **self.heights.values(), **limits)


class GamePanel(QWidget):
    status_changed = Signal(str)

    def __init__(self, settings, start, advance, finish):
        super().__init__()
        self.advance_game = advance
        self.engine_timeout = settings.engine.timeout
        self.selection = None
        self.active_board = None
        self._session = None
        self._record_key = None
        self._saved_fen = None
        layout = QVBoxLayout(self)
        self.setup = QWidget()
        self.setup.setObjectName("card")
        form = QFormLayout(self.setup)
        self.mode = QComboBox()
        for label, value in (("Игра на экране", "screen"), ("Доска и камера · ответ вручную", "camera"),
                             ("Доска, камера и рука", "robot"), ("Ручной ввод + рука (USB)", "manual_robot")):
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(max(0, self.mode.findData(settings.mode)))
        self.color = QComboBox()
        self.color.addItem("Соперник чёрными", chess.BLACK)
        self.color.addItem("Соперник белыми", chess.WHITE)
        self.color.setCurrentIndex(int(settings.robot_color))
        form.addRow(self.mode, self.color)
        self.fen = QLineEdit(settings.fen)
        fen = QHBoxLayout()
        fen.addWidget(self.fen, 1)
        attach_button(fen, "Начальная позиция", lambda: self.fen.setText(chess.STARTING_FEN))
        form.addRow("FEN", fen)
        engine = QHBoxLayout()
        self.fish = QCheckBox("Stockfish")
        self.fish.setChecked(settings.use_stockfish)
        self.path = QLineEdit(settings.engine.path)
        self.path.setPlaceholderText("Исполняемый файл Stockfish")
        self.engine_file = attach_button(engine, "Выбрать файл…", self._pick_engine)
        engine.insertWidget(0, self.fish)
        engine.insertWidget(1, self.path, 1)
        self.think_time = QDoubleSpinBox()
        self.think_time.setRange(0.01, 30)
        self.think_time.setSuffix(" с")
        self.think_time.setValue(settings.engine.time)
        self.depth = QSpinBox()
        self.depth.setRange(0, 50)
        self.depth.setSpecialValueText("Авто")
        self.depth.setValue(settings.engine.depth or 0)
        engine.addWidget(QLabel("Время"))
        engine.addWidget(self.think_time)
        engine.addWidget(QLabel("Глубина"))
        engine.addWidget(self.depth)
        form.addRow(engine)
        self.auto = QCheckBox("Автоматически считывать ходы с камеры")
        self.auto.setChecked(settings.auto_camera)
        self.confirm_moves = QCheckBox("Подтверждать каждое движение робота")
        self.confirm_moves.setChecked(True)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.fish.toggled.connect(self._mode_changed)
        cameras = QHBoxLayout()
        cameras.addWidget(self.auto)
        cameras.addWidget(self.confirm_moves)
        self.start = attach_button(cameras, "Начать партию", start)
        self.start.setProperty("role", "primary")
        form.addRow(cameras)
        layout.addWidget(self.setup)

        row = QHBoxLayout()
        self.board = BoardView()
        self.board.picked.connect(self._select_square)
        row.addWidget(self.board, 6)
        panel = QWidget()
        panel.setObjectName("card")
        right = QVBoxLayout(panel)
        self.title = QLabel("Выберите режим и начните партию")
        self.title.setObjectName("title")
        self.title.setWordWrap(True)
        right.addWidget(self.title)
        self.subtitle = QLabel()
        self.subtitle.setObjectName("muted")
        self.subtitle.setWordWrap(True)
        right.addWidget(self.subtitle)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Здесь появятся запись партии и подсказки.")
        right.addWidget(self.log, 1)
        actions = QHBoxLayout()
        self.move = QLineEdit()
        self.move.setPlaceholderText("Ход · e2e4, e4, Nf3, O-O")
        self.move.returnPressed.connect(self._advance)
        actions.addWidget(self.move, 1)
        self.candidates = QComboBox()
        self.candidates.hide()
        actions.addWidget(self.candidates, 1)
        self.turn = attach_button(actions, "Ход", self._advance)
        self.turn.setProperty("role", "primary")
        right.addLayout(actions)
        self.live_auto = QCheckBox(self.auto.text())
        self.live_auto.setChecked(self.auto.isChecked())
        self.live_auto.toggled.connect(self.auto.setChecked)
        self.auto.toggled.connect(self.live_auto.setChecked)
        right.addWidget(self.live_auto)
        edits = QHBoxLayout()
        self.undo = attach_button(edits, "Отменить ход", self._undo)
        self.undo.setToolTip("Вернуть позицию перед вашим последним ходом и ответом соперника")
        self.draw = attach_button(edits, "Заявить ничью", self._declare_draw)
        self.draw.setToolTip("При троекратном повторении позиции или по правилу 50 ходов")
        self.resign = attach_button(edits, "Сдаться", self._resign)
        right.addLayout(edits)
        tools = QHBoxLayout()
        self.flip = attach_button(tools, "Повернуть", self._flip)
        self.copy_fen = attach_button(tools, "Скопировать FEN", self._copy_fen)
        self.pgn = attach_button(tools, "Сохранить PGN…", self._save_pgn)
        self.pgn.setEnabled(False)
        right.addLayout(tools)
        self.finish = attach_button(right, "Закрыть партию", finish)
        self.game_record = None
        row.addWidget(panel, 5)
        layout.addLayout(row, 1)
        self.color.currentIndexChanged.connect(self._preview)
        self.fen.textChanged.connect(self._preview)
        self._mode_changed()
        self.refresh(None, True)
        self._preview()

    def _mode_changed(self):
        mode = self.mode.currentData()
        self.confirm_moves.setVisible(mode in ("robot", "manual_robot"))
        self.auto.setVisible(mode in ("camera", "robot"))
        for field in (self.path, self.think_time, self.depth):
            field.setEnabled(self.fish.isChecked())
        self._preview()

    def _preview(self):
        if self._session is not None:
            return
        self.board.flipped = bool(self.color.currentData())
        try:
            board = chess.Board(self.fen.text().strip() or chess.STARTING_FEN)
            if not board.is_valid():
                raise ValueError
        except ValueError:
            self.title.setText("Проверьте позицию FEN")
            self.subtitle.setText("Для начала партии нужна корректная расстановка.")
            self._saved_fen = None
            self.copy_fen.setEnabled(False)
            self._draw(chess.Board.empty())
            return
        self._saved_fen = board.fen()
        self.copy_fen.setEnabled(True)
        self.title.setText("Вы играете за " + ("чёрных" if self.board.flipped else "белых"))
        self.subtitle.setText({
            "manual_robot": "Сделайте ход на доске, уберите руки и щёлкните фигуру и клетку назначения или введите ход. Рука выполнит ответ без проверки камерой.",
            "screen": "После старта выберите фигуру и клетку или введите ход. Рука и камера не используются.",
            "camera": "Делайте ходы на доске за обе стороны. Камера проверит расстановку.",
            "robot": "Проверьте карту, высоты и камеру. Ответ соперника выполнит реальная рука.",
        }[self.mode.currentData()])
        self._draw(board)

    def _pick_engine(self):
        path, _ = QFileDialog.getOpenFileName(self, "Исполняемый файл Stockfish")
        if path:
            self.path.setText(path)
            self.fish.setChecked(True)

    def settings(self):
        return GameSettings(self.mode.currentData(), self.fish.isChecked(), bool(self.color.currentData()),
                            self.fen.text().strip() or chess.STARTING_FEN,
                            EngineConfig(self.path.text().strip() or "stockfish", self.think_time.value(),
                                         self.depth.value() or None, self.engine_timeout), self.auto.isChecked())

    def restore_settings(self, settings):
        self.mode.setCurrentIndex(self.mode.findData(settings.mode))
        self.color.setCurrentIndex(int(settings.robot_color))
        self.fen.setText(settings.fen)
        self.fish.setChecked(settings.use_stockfish)
        self.path.setText(settings.engine.path)
        self.think_time.setValue(settings.engine.time)
        self.depth.setValue(settings.engine.depth or 0)
        self.engine_timeout = settings.engine.timeout
        self.auto.setChecked(settings.auto_camera)
        self.confirm_moves.setChecked(True)
        self._mode_changed()

    def _draw(self, board):
        self.board.pieces = board.piece_map()
        self.board.selected = self.selection
        self.board.legal = {m.to_square for m in board.legal_moves if m.from_square == self.selection} \
            if self.selection is not None else set()
        self.board.last = {board.peek().from_square, board.peek().to_square} if board.move_stack else set()
        self.board.check = board.king(board.turn) if board.is_check() else None
        self.board.tips = {s: f"{chess.square_name(s)} · {PIECE_NAMES[p.symbol().lower()]}"
                           for s, p in self.board.pieces.items()}
        self.board.caution.clear()
        self.board.unreachable.clear()
        self.board.update()

    def _flip(self):
        self.board.flipped = not self.board.flipped
        self.board.update()

    def _copy_fen(self):
        if self._saved_fen:
            QApplication.clipboard().setText(self._saved_fen)
            self.status_changed.emit("Позиция FEN скопирована.")

    def _undo(self):
        if self.undo.isEnabled() and self._session and self._session.can_undo_turn:
            self._session.undo_turn()
            self.render(self._session, GameState.WAIT_HUMAN)
            self.refresh(self._session, True)
            self.status_changed.emit("Восстановлена позиция перед вашим ходом.")

    def _declare_draw(self):
        if self.draw.isEnabled() and self._session:
            self._session.game.claim_draw()
            self.render(self._session, GameState.FINISHED)
            self.refresh(self._session, True)
            self.status_changed.emit(self.title.text())

    def _resign(self):
        session = self._session
        if session is None or not self.resign.isEnabled():
            return
        answer = QMessageBox.question(
            self, "Сдаться?", "Победа будет записана сопернику. Отменить сдачу нельзя.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Ok and self._session is session and self.resign.isEnabled():
            session.game.resign(not session.settings.robot_color)
            self.render(session, GameState.FINISHED)
            self.refresh(session, True)
            self.status_changed.emit(self.title.text())

    def _select_square(self, square):
        board = self.active_board
        if board is None or not self.move.isEnabled():
            return
        if square == self.selection:
            self.selection = None
        elif (piece := board.piece_at(square)) is not None and piece.color == board.turn:
            self.selection = square
        elif self.selection is not None:
            moves = [move for move in board.legal_moves if move.from_square == self.selection and move.to_square == square]
            if len(moves) > 1:
                options = [PIECE_NAMES[chess.piece_symbol(move.promotion)] for move in moves]
                chosen, ok = QInputDialog.getItem(self, "Превращение", "Выберите фигуру", options, editable=False)
                moves = [moves[options.index(chosen)]] if ok else []
            if moves and self.active_board is board and self.move.isEnabled():
                self.selection = None
                self.move.setText(moves[0].uci())
                self._draw(board)
                self._advance()
                return
        self._draw(board)

    def _advance(self):
        if not self.turn.isEnabled():
            return
        if self.candidates.isVisibleTo(self):
            move = self.candidates.currentData()
        else:
            move = self.move.text().strip() if self.move.isEnabled() else None
        self.advance_game(move or None)

    def _record(self, session, outcome):
        key = (session.game, session.game.history, outcome)
        if key == self._record_key:
            return
        self._record_key = key
        board = session.game.board
        self.game_record = chess.pgn.Game.from_board(board)
        opponent = "Stockfish" if session.settings.use_stockfish else "SCARA"
        headers = self.game_record.headers
        headers["Event"] = "SCARA"
        headers["Date"] = self._date
        headers["White"], headers["Black"] = (opponent, "Human") if session.settings.robot_color else ("Human", opponent)
        if outcome:
            headers["Result"] = outcome.result()
        self._moves_text = str(self.game_record.mainline())
        self._saved_fen = board.fen()
        self.copy_fen.setEnabled(True)
        self.pgn.setEnabled(bool(board.move_stack or outcome))

    def render(self, session, state):
        if self._session is not session:
            self._date = date.today().strftime("%Y.%m.%d")
            self.board.flipped = session.settings.robot_color
        self._session = session
        self.selection = None
        board = session.game.board
        controller = session.controller
        self.active_board = board if not session.settings.uses_camera else None
        self._draw(board)
        outcome = session.game.outcome
        self._record(session, outcome)
        self.move.clear()
        self.candidates.clear()
        self.candidates.hide()
        log = []
        if board.move_stack:
            log.append(self._moves_text + "\n")
            log.append("Последние ходы · " + "  ".join(move.uci() for move in board.move_stack[-2:]))
        self.title.setText("Ход " + ("белых" if board.turn else "чёрных") + (" · шах" if board.is_check() else ""))
        engine = "Stockfish" if session.settings.use_stockfish else "Встроенный соперник"
        self.subtitle.setText(f"{engine} · вы играете за " + ("чёрных" if session.settings.robot_color else "белых"))
        if controller is not None:
            self.board.unreachable.update(chess.parse_square(s) for s in controller.problem_squares)
            if session.settings.uses_arm:
                self.subtitle.setText(self.subtitle.text() + f" · свободных слотов {len(controller.free_slots)}")
            if session.settings.uses_camera and not controller.has_reference:
                self.title.setText("Проверка расстановки")
                log.append("Расставьте фигуры по FEN и проверьте начальный кадр.")
            elif state is GameState.AWAIT_APPROVAL:
                self.title.setText("Подтвердите ответ руки")
                move = controller.proposal.move
                self.board.caution.update((move.from_square, move.to_square))
            elif state in (GameState.AWAIT_MANUAL, GameState.VERIFY_ROBOT):
                self.title.setText("Нужен ручной ход" if state is GameState.AWAIT_MANUAL else "Проверка ответа по камере")
                move = controller.pending_move
                self.board.caution.update((move.from_square, move.to_square))
            log.extend(session.instructions)
            if controller.error:
                self.title.setText("Партия остановлена")
                log.append(controller.error)
            elif controller.last_observation_timeout:
                log.append("Камера: " + controller.last_observation_timeout)
            elif controller.feedback:
                log.append(controller.feedback)
            elif controller.last_detection and controller.state == GameState.WAIT_HUMAN:
                detection = controller.last_detection
                log.append(detection.reason)
                if len(detection.candidates) > 1 and detection.move is None:
                    self.candidates.addItem("Выберите ход или считайте заново", None)
                    for move in detection.candidates:
                        self.candidates.addItem(move.uci(), move.uci())
                    self.candidates.show()
        if outcome is not None:
            reason = {
                "CHECKMATE": "Мат", "STALEMATE": "Пат", "INSUFFICIENT_MATERIAL": "Недостаточно материала",
                "RESIGNATION": "Сдача", "THREEFOLD_REPETITION": "Троекратное повторение",
                "FIVEFOLD_REPETITION": "Пятикратное повторение", "FIFTY_MOVES": "Правило 50 ходов",
                "SEVENTYFIVE_MOVES": "Правило 75 ходов",
            }.get(outcome.termination.name, "Партия завершена")
            self.title.setText(f"{reason} · {outcome.result()}")
            log.append(f"Партия завершена. Результат {outcome.result()}.")
        content = "\n".join(log)
        if self.log.toPlainText() != content:
            self.log.setPlainText(content)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def refresh(self, session, idle):
        active = session is not None
        screen = active and session.controller is None
        self.setup.setVisible(not active)
        self.setup.setEnabled(idle and not active)
        self.finish.setVisible(active)
        self.finish.setEnabled(active)
        self.live_auto.setVisible(active and session.settings.uses_camera)
        self.move.setVisible(active and not session.settings.uses_camera)
        self.turn.setVisible(active)
        for action in (self.undo, self.draw, self.resign):
            action.setVisible(screen)
            action.setEnabled(False)
        if not active:
            self.candidates.hide()
            if self._session is not None:
                self._session = self.active_board = self.selection = None
                self._preview()
        self.candidates.setEnabled(idle and active)
        self.move.setEnabled(False)
        self.turn.setEnabled(False)
        if not idle or not active:
            return
        finished = session.game.outcome is not None or (
            not screen and session.controller.state in (GameState.ERROR, GameState.FINISHED)
        )
        self.turn.setEnabled(not finished)
        if screen:
            human = session.game.turn != session.settings.robot_color
            self.move.setEnabled(human and not finished)
            self.turn.setText("Сделать ход" if human else "Повторить ответ")
            self.undo.setEnabled(session.can_undo_turn)
            self.draw.setEnabled(not finished and human and session.game.board.can_claim_draw())
            self.resign.setEnabled(not finished and human)
        else:
            if session.controller.state is GameState.AWAIT_APPROVAL:
                title = "Выполнить ответ по USB"
            elif session.controller.state is GameState.AWAIT_MANUAL:
                title = "Проверить ручной ход" if session.settings.uses_camera else "Подтвердить ручной ответ"
            elif not session.settings.uses_camera:
                human = session.game.turn != session.settings.robot_color
                self.move.setEnabled(human and not finished)
                title = "Отправить ход" if human else "Рассчитать ответ"
            elif session.controller.state is GameState.VERIFY_ROBOT:
                title = "Проверить ответ"
            elif not session.controller.has_reference:
                title = "Проверить расстановку"
            else:
                title = "Считать ход"
            self.turn.setText(title)

    def _save_pgn(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить партию", "scara-game.pgn", "PGN (*.pgn)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if path:
            output = Path(path)
            try:
                with (output if output.suffix else output.with_suffix(".pgn")).open("x", encoding="utf-8") as file:
                    print(self.game_record, file=file)
                self.status_changed.emit(f"Партия сохранена в {file.name}")
            except OSError as error:
                QMessageBox.warning(self, "Сохранение партии", str(error))
