"""Dialogs and panels for hardware and game settings."""

from dataclasses import replace
from pathlib import Path

import chess
import chess.pgn
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QPushButton, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from src.chess_core.engine import EngineConfig
from src.controller.game_controller import GameState
from src.robot.scara_config import FIRMWARE_Z_MAX, FIRMWARE_Z_MIN, PieceHeights
from src.robot.workbench_settings import GameSettings


PIECE_NAMES = dict(zip("pnbrqk", ("Пешка", "Конь", "Слон", "Ладья", "Ферзь", "Король")))


def attach_button(layout, label, callback):
    button = QPushButton(label)
    button.clicked.connect(callback)
    layout.addWidget(button)
    return button


class HeightFields(QWidget):
    def __init__(self, config, current_z=None):
        super().__init__()
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.direction = QComboBox()
        self.direction.addItem("Z+ вверх", True)
        self.direction.addItem("Z− вверх", False)
        self.direction.setCurrentIndex(self.direction.findData(config.z_positive_up))
        form.addRow("Направление подъёма", self.direction)

        self.fields = {}
        self.config = config
        for key, title, value in (
            ("min_z", "Минимальная координата Z", config.lower_z),
            ("max_z", "Максимальная координата Z", config.upper_z),
            ("travel_z", "Z переноса", config.travel_z),
            ("grip_z", "Общая Z захвата", config.grip_z),
            ("release_z", "Общая Z отпускания", config.release_z),
            ("clearance", "Запас над фигурами", config.clearance),
        ):
            field = QDoubleSpinBox()
            field.setDecimals(3)
            limits = (0, 100) if key == "clearance" else (FIRMWARE_Z_MIN, FIRMWARE_Z_MAX)
            field.setRange(*limits)
            field.setSuffix(" мм")
            field.setValue(value)
            self.fields[key] = field
            row = QHBoxLayout()
            row.addWidget(field)
            if current_z is not None and key in ("travel_z", "grip_z", "release_z"):
                attach_button(row, "Из текущей Z", lambda checked=False, spin=field: spin.setValue(current_z))
            form.addRow(title, row)
        layout.addLayout(form)
        self.order = QLabel()
        self.order.setWordWrap(True)
        self.direction.currentIndexChanged.connect(self._show_order)
        self._show_order()
        layout.addWidget(self.order)
        layout.addWidget(QLabel("Пустые поля Z используют общие высоты. Высота фигуры задаёт препятствие при переносе."))
        self.pieces = QTableWidget(6, 3)
        self.pieces.setVerticalHeaderLabels(tuple(PIECE_NAMES.values()))
        self.pieces.setHorizontalHeaderLabels(("Высота, мм", "Z захвата, мм", "Z отпускания, мм"))
        self.pieces.horizontalHeader().setStretchLastSection(True)
        for row, key in enumerate(PIECE_NAMES):
            profile = config.piece_heights.get(key, PieceHeights())
            for col, value in enumerate((profile.height, profile.grip_z, profile.release_z)):
                self.pieces.setItem(row, col, QTableWidgetItem("" if value is None else str(value)))
        layout.addWidget(self.pieces)

    def _show_order(self):
        self.order.setText(
            "Z захвата ≤ Z отпускания < Z переноса." if self.direction.currentData()
            else "Z переноса < Z отпускания ≤ Z захвата."
        )

    def values(self):
        result = {key: field.value() for key, field in self.fields.items()}
        used_z = (0.0, result["travel_z"], result["grip_z"], result["release_z"])
        for key, bound in (("min_z", min(used_z)), ("max_z", max(used_z))):
            if getattr(self.config, key) is None and result[key] == bound:
                result[key] = None
        pieces = {}
        for row, key in enumerate(PIECE_NAMES):
            text = [self.pieces.item(row, col).text().strip() for col in range(3)]
            if any(text):
                pieces[key] = PieceHeights(*(float(value.replace(",", ".")) if value else None for value in text))
        return result | {"z_positive_up": self.direction.currentData(), "piece_heights": pieces}


class HeightSettings(QDialog):
    def __init__(self, config, parent, current_z=None):
        super().__init__(parent)
        self.config = config
        self.current_z = current_z
        self.setWindowTitle("Высоты Z")
        self.resize(655, 575)
        layout = QVBoxLayout(self)
        self.heights = HeightFields(config, current_z)
        layout.addWidget(self.heights)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            config = replace(self.config, **self.heights.values())
            if self.current_z is not None and not config.lower_z <= self.current_z <= config.upper_z:
                raise ValueError(f"В пределах Z должна оставаться текущая координата {self.current_z:g} мм.")
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.config = config
        super().accept()


class ArmSettings(QDialog):
    def __init__(self, config, parent):
        super().__init__(parent)
        self.setWindowTitle("Рабочая область и фигуры")
        self.resize(655, 565)
        self.config = config
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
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
        tabs.addTab(self.heights, "Высоты Z и фигуры")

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

        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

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

    def accept(self):
        try:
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
            self.config = replace(self.config, **{key: field.value() for key, field in self.fields.items()},
                                  slots=slots, reserve=reserve, posts=posts, **self.heights.values(), **limits)
        except ValueError as error:
            self.error.setText(str(error))
            return
        super().accept()


class GamePanel(QWidget):
    def __init__(self, settings, start, advance, finish):
        super().__init__()
        self.advance_game = advance
        self.engine_timeout = settings.engine.timeout
        self.selection = None
        self.active_board = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.mode = QComboBox()
        for label, value in (("Игра на экране", "screen"), ("Доска и камера · ответ вручную", "camera"),
                             ("Доска, камера и рука", "robot")):
            self.mode.addItem(label, value)
        self.mode.setCurrentIndex(max(0, self.mode.findData(settings.mode)))
        self.color = QComboBox()
        self.color.addItem("Соперник чёрными", chess.BLACK)
        self.color.addItem("Соперник белыми", chess.WHITE)
        self.color.setCurrentIndex(int(settings.robot_color))
        form.addRow(self.mode, self.color)
        self.fen = QLineEdit(settings.fen)
        form.addRow("Начальная позиция FEN", self.fen)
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
        self.confirm_moves.setVisible(settings.mode == "robot")
        self.mode.currentIndexChanged.connect(lambda: self.confirm_moves.setVisible(self.mode.currentData() == "robot"))
        cameras = QHBoxLayout()
        cameras.addWidget(self.auto)
        cameras.addWidget(self.confirm_moves)
        form.addRow(cameras)
        layout.addLayout(form)

        row = QHBoxLayout()
        self.board = QTableWidget(8, 8)
        self.board.setHorizontalHeaderLabels(tuple("abcdefgh"))
        self.board.setVerticalHeaderLabels(tuple("87654321"))
        self.board.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.board.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.board.cellClicked.connect(self._select_square)
        for column in range(8):
            self.board.setColumnWidth(column, 38)
            self.board.setRowHeight(column, 36)
        self.board.setFixedSize(330, 319)
        row.addWidget(self.board)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        row.addWidget(self.log, 1)
        layout.addLayout(row)
        actions = QHBoxLayout()
        self.start = attach_button(actions, "Начать партию", start)
        self.move = QLineEdit()
        self.move.setPlaceholderText("Ход, например e2e4")
        self.move.returnPressed.connect(self._advance)
        actions.addWidget(self.move, 1)
        self.candidates = QComboBox()
        self.candidates.hide()
        actions.addWidget(self.candidates, 1)
        self.turn = attach_button(actions, "Ход", self._advance)
        self.finish = attach_button(actions, "Завершить партию", finish)
        self.pgn = attach_button(actions, "Сохранить PGN…", self._save_pgn)
        self.pgn.setEnabled(False)
        self.game_record = None
        layout.addLayout(actions)
        self.refresh(None, True)
        self._draw(chess.Board())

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

    def _draw(self, board):
        for rank in range(8):
            for file in range(8):
                square = chess.square(file, rank)
                piece = board.piece_at(square)
                item = QTableWidgetItem(piece.unicode_symbol() if piece else "")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setBackground(QBrush(QColor("#eadcc4" if (rank + file) % 2 else "#b78d6a")))
                item.setForeground(QBrush(QColor("#241a14")))
                font = item.font()
                font.setPointSize(19)
                item.setFont(font)
                self.board.setItem(7 - rank, file, item)

    def _select_square(self, row, column):
        board = self.active_board
        if board is None or not self.move.isEnabled():
            return
        square = chess.square(column, 7 - row)
        if (piece := board.piece_at(square)) is not None and piece.color == board.turn:
            self.selection = square
        elif self.selection is not None:
            moves = [move for move in board.legal_moves if move.from_square == self.selection and move.to_square == square]
            self.selection = None
            if len(moves) > 1:
                options = [PIECE_NAMES[chess.piece_symbol(move.promotion)] for move in moves]
                chosen, ok = QInputDialog.getItem(self, "Превращение", "Выберите фигуру", options, editable=False)
                moves = [moves[options.index(chosen)]] if ok else []
            if moves:
                self.move.setText(moves[0].uci())
                self._advance()

    def _advance(self):
        candidate = self.candidates.currentData() if self.candidates.isVisibleTo(self) else None
        self.advance_game(candidate or self.move.text().strip().lower() or None)

    def render(self, session, state):
        self.selection = None
        board = session.game.board
        self.active_board = board if session.controller is None else None
        self._draw(board)
        self.game_record = chess.pgn.Game.from_board(board)
        self.pgn.setEnabled(bool(session.game.history))
        self.move.clear()
        self.candidates.clear()
        self.candidates.hide()
        log = []
        if session.game.history:
            log.append("Ходы · " + " ".join(move.uci() for move in session.game.history))
        log.extend(session.instructions)
        if session.controller is not None:
            controller = session.controller
            if controller.error:
                log.append(controller.error)
            elif controller.last_observation_timeout:
                log.append("Камера: " + controller.last_observation_timeout)
            elif controller.feedback:
                log.append(controller.feedback)
            elif controller.last_detection and controller.state == GameState.WAIT_HUMAN:
                log.append(controller.last_detection.reason)
                if controller.last_detection.candidates:
                    log.append("Кандидаты: " + ", ".join(move.uci() for move in controller.last_detection.candidates))
                    if len(controller.last_detection.candidates) > 1 and controller.last_detection.move is None:
                        self.candidates.addItem("Выберите подтверждённый ход", None)
                        for move in controller.last_detection.candidates:
                            self.candidates.addItem(move.uci(), move.uci())
                        self.candidates.show()
            if not controller.has_reference:
                log.append("Расставьте фигуры по FEN и проверьте начальный кадр.")
        outcome = session.game.outcome
        if state is GameState.FINISHED and outcome is not None:
            log.append(f"Партия завершена. Результат {outcome.result()}.")
            self.game_record.headers["Result"] = outcome.result()
        self.log.setPlainText("\n".join(log))

    def refresh(self, session, idle):
        active = session is not None
        for field in (self.mode, self.color, self.fen, self.fish, self.engine_file,
                      self.path, self.think_time, self.depth, self.start):
            field.setEnabled(idle and not active)
        self.auto.setEnabled(not active or session.controller is not None)
        self.confirm_moves.setEnabled(idle and not active)
        self.finish.setEnabled(active)
        self.move.setVisible(not active or session.controller is None)
        if not active:
            self.candidates.hide()
        self.candidates.setEnabled(idle and active)
        if not idle:
            self.move.setEnabled(False)
            self.turn.setEnabled(False)
            return
        screen = active and session.controller is None
        finished = active and (session.game.outcome is not None or (
            session.controller is not None and session.controller.state is GameState.ERROR
        ))
        self.move.setEnabled(idle and screen and not finished)
        self.turn.setEnabled(idle and active and not finished)
        self.turn.setText("Ход")
        if active and not screen:
            if session.controller.state is GameState.AWAIT_APPROVAL:
                title = "Выполнить ответ по USB"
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
            except OSError as error:
                QMessageBox.warning(self, "Сохранение партии", str(error))
