"""Presentation and input widgets shared by the SCARA desktop tabs."""

import chess
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen, QPalette
from PySide6.QtWidgets import QApplication, QLineEdit, QToolTip, QWidget


def apply_theme(window):
    """Match the system appearance. Keep the same contrasts on macOS and Windows."""
    dark = QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128
    bg, card, text, soft, edge, muted, accent, tint, hover, danger, success = (
        ("#141c27", "#1d2836", "#f0f5fa", "#263447", "#3b4c62", "#9aaec2", "#137d76",
         "#1c474a", "#335063", "#bf4148", "#80e0c5") if dark else
        ("#eef2f6", "#ffffff", "#172b40", "#f2f6f9", "#d5dfe8", "#526980", "#086e69",
         "#dff3ef", "#ebf5f4", "#bc2e3b", "#08665c")
    )
    window.setObjectName("workbench")
    window.setStyleSheet(f"""
        QMainWindow#workbench, QWidget#shell, QDialog {{ background: {bg}; }}
        QWidget {{ color: {text}; font-size: 13px; }}
        QScrollArea, QWidget#pages {{ border: 0; background: {bg}; }}
        QGroupBox, QWidget#card {{
            border: 1px solid {edge}; border-radius: 10px; background: {card};
        }}
        QGroupBox {{ margin-top: 12px; padding: 14px 6px 6px; font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; top: 3px;
            padding: 2px 6px; color: {text}; background: {card}; border-radius: 4px; }}
        QTabWidget::pane {{ border: 0; padding: 6px 0 0; }}
        QTabBar::tab {{ color: {muted}; padding: 8px 13px; margin-right: 3px;
            border: 1px solid transparent; border-radius: 6px; }}
        QTabBar::tab:selected {{ color: {success}; background: {card};
            border: 1px solid {edge}; font-weight: 600; }}
        QTabBar::tab:hover:!selected {{ background: {hover}; }}
        QMenu {{ border: 1px solid {edge}; padding: 5px; background: {card}; }}
        QMenu::item {{ padding: 6px 12px; border-radius: 4px; }}
        QMenu::item:selected {{ background: {tint}; color: {success}; }}
        QMenu::item:disabled {{ color: {muted}; }}
        QPushButton, QToolButton {{
            border: 1px solid {edge}; padding: 5px 10px; border-radius: 6px;
            background: {card}; min-height: 17px; font-weight: 500;
        }}
        QPushButton:hover, QToolButton:hover {{ background: {hover}; border-color: {muted}; }}
        QPushButton:pressed, QToolButton:pressed {{ background: {tint}; }}
        QPushButton[role="primary"] {{ background: {accent}; border-color: {accent}; color: white; }}
        QPushButton[role="primary"]:hover {{ background: #0c8b80; }}
        QPushButton[role="primary"]:pressed {{ background: #04534f; }}
        QPushButton[role="stop"] {{ background: {danger}; color: white; font-weight: 700; border-color: {danger}; }}
        QPushButton[role="stop"]:hover {{ background: #d93848; }}
        QPushButton[role="jog"], QPushButton[role="step"] {{ padding: 3px 1px; font-size: 16px; }}
        QPushButton[role="step"] {{ color: {success}; background: {tint}; border-color: {tint}; }}
        QPushButton[role="step"]:hover {{ border-color: {success}; }}
        QPushButton:disabled, QPushButton[role]:disabled, QToolButton:disabled {{
            background: {soft}; color: {muted}; border-color: {edge}; font-weight: 400;
        }}
        QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QPlainTextEdit, QTableWidget {{
            border: 1px solid {edge}; border-radius: 6px; background: {card};
            selection-background-color: {accent}; selection-color: white; padding: 4px;
        }}
        QComboBox QLineEdit {{ border: 0; padding: 0; }}
        QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {{ min-height: 19px; }}
        QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {{
            color: {muted}; background: {soft};
        }}
        QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QPushButton:focus {{
            border-color: #168d92;
        }}
        QSlider::groove:horizontal {{ height: 5px; background: {edge}; border-radius: 2px; }}
        QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
        QSlider::handle:horizontal {{ width: 14px; margin: -5px 0; border-radius: 7px;
            background: {card}; border: 2px solid {accent}; }}
        QSlider::handle:horizontal:disabled {{ border-color: {muted}; }}
        QSlider::sub-page:horizontal:disabled {{ background: {muted}; }}
        QTableWidget {{ gridline-color: {edge}; alternate-background-color: {soft}; }}
        QHeaderView::section {{ background: {soft}; border: none; padding: 6px; color: {muted}; }}
        QLabel#brand {{ font-size: 18px; font-weight: 750; letter-spacing: 1px; }}
        QLabel#status {{ background: {card}; border-left: 3px solid {accent}; padding: 6px 9px; }}
        QLabel#readout {{ background: {soft}; color: {success}; padding: 7px; border-radius: 6px;
                          font-weight: 600; font-size: 15px; }}
        QLabel#muted {{ color: {muted}; }}
        QLabel#title {{ font-size: 17px; font-weight: 650; }}
        QLabel[badge] {{ color: {muted}; background: {card}; border-radius: 10px; padding: 4px 10px; }}
        QLabel[badge="active"] {{ background: {tint}; color: {success}; font-weight: 600; }}
        QPlainTextEdit#console {{ background: #111f2e; color: #b8e3de; border: 0; padding: 10px; }}
        QProgressBar {{ border: 0; background: {edge}; border-radius: 2px; }}
        QProgressBar::chunk {{ background: {accent}; border-radius: 2px; }}
    """)


def set_badge(label, text, active):
    label.setText(text)
    state = "active" if active else "off"
    if label.property("badge") != state:
        label.setProperty("badge", state)
        label.style().unpolish(label)
        label.style().polish(label)


class HistoryLine(QLineEdit):
    """Local, bounded history. Selecting an entry never sends it."""

    def __init__(self):
        super().__init__()
        self._history = []
        self._index = 0
        self._draft = ""

    def remember(self, line):
        if not self._history or self._history[-1] != line:
            self._history = [*self._history[-49:], line]
        self._index = len(self._history)
        self._draft = ""

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self._history:
            if self._index == len(self._history):
                self._draft = self.text()
            direction = -1 if event.key() == Qt.Key.Key_Up else 1
            self._index = max(0, min(len(self._history), self._index + direction))
            self.setText(self._draft if self._index == len(self._history) else self._history[self._index])
            return
        super().keyPressEvent(event)


class BoardView(QWidget):
    """Square map and move picker. Emits a chess square, never a motor command."""

    picked = Signal(int)

    def __init__(self, *, coordinates=False):
        super().__init__()
        self.coordinates = coordinates
        self.flipped = False
        self.pieces = {}
        self.selected = None
        self.target = None
        self.legal = set()
        self.last = set()
        self.check = None
        self.anchors = set()
        self.unreachable = set()
        self.caution = set()
        self.tips = {}
        self._cursor = chess.A1
        self._hover = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Карта клеток" if coordinates else "Шахматная доска")
        self.setMinimumSize(250, 250)
        families = QFontDatabase.families()
        self._symbols = next((name for name in ("Apple Symbols", "Segoe UI Symbol", "DejaVu Sans")
                              if name in families), self.font().family())

    def sizeHint(self):
        return QSize(390, 390)

    def _layout(self):
        step = max(1, (min(self.width(), self.height()) - 38) // 8)
        return (self.width() - 8 * step) // 2, (self.height() - 8 * step) // 2, step

    def rect_for(self, square):
        x, y, step = self._layout()
        file, rank = chess.square_file(square), chess.square_rank(square)
        col, row = (7 - file, rank) if self.flipped else (file, 7 - rank)
        return QRectF(x + col * step, y + row * step, step, step)

    def square_at(self, position):
        x, y, step = self._layout()
        col, row = int((position.x() - x) // step), int((position.y() - y) // step)
        if 0 <= row < 8 and 0 <= col < 8:
            return chess.square(7 - col, row) if self.flipped else chess.square(col, 7 - row)
        return None

    def mousePressEvent(self, event):
        square = self.square_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton and square is not None:
            self._cursor = square
            self.picked.emit(square)
            self.update()

    def mouseMoveEvent(self, event):
        square = self.square_at(event.position())
        if square != self._hover:
            self._hover = square
            QToolTip.hideText()
            self.setToolTip(self.tips.get(square, ""))
            self.update()

    def leaveEvent(self, event):
        self._hover = None
        self.update()

    def keyPressEvent(self, event):
        offsets = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                   Qt.Key.Key_Up: (0, 1), Qt.Key.Key_Down: (0, -1)}
        if event.key() in offsets:
            dx, dy = offsets[event.key()]
            direction = -1 if self.flipped else 1
            col = min(7, max(0, chess.square_file(self._cursor) + dx * direction))
            rank = min(7, max(0, chess.square_rank(self._cursor) + dy * direction))
            self._cursor = chess.square(col, rank)
            self.update()
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.picked.emit(self._cursor)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        _, _, step = self._layout()
        align = Qt.AlignmentFlag.AlignCenter
        label_font = QFont(self.font())
        label_font.setPixelSize(min(14, max(10, step // 3)))
        label_font.setBold(True)
        piece_font = QFont(self._symbols)
        piece_font.setPixelSize(int(step * 0.79))
        for square in chess.SQUARES:
            rect = self.rect_for(square)
            file, rank = chess.square_file(square), chess.square_rank(square)
            light = bool((file + rank) % 2)
            background = "#e7ede9" if light else "#91afaf"
            if square in self.last:
                background = "#f4e3a9" if light else "#dbc47a"
            if square in self.caution:
                background = "#f1d395"
            if square in self.unreachable or square == self.check:
                background = "#f3a5a3"
            if square == self.target:
                background = "#f3bf64"
            if square == self.selected:
                background = "#07665f"
            p.fillRect(rect, QColor(background))
            p.setFont(label_font)
            p.setPen(self.palette().color(QPalette.ColorRole.WindowText))
            if file == (7 if self.flipped else 0):
                p.drawText(rect.adjusted(-19, 0, -step, 0), align, str(rank + 1))
            if rank == (7 if self.flipped else 0):
                p.drawText(rect.adjusted(0, step, 0, 19), align, chess.FILE_NAMES[file])
            if self.coordinates:
                p.setPen(QColor("#ffffff" if square == self.selected else "#173b43"))
                p.drawText(rect, align, chess.square_name(square))
            if square in self.anchors:
                p.setBrush(QColor("#ee962c"))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(rect.topLeft() + QPointF(6, 6), 3.2, 3.2)
            if square in self.pieces:
                piece = self.pieces[square]
                p.setFont(piece_font)
                p.setPen(QColor("#fffdf6" if piece.color else "#152839"))
                p.drawText(rect, align, piece.unicode_symbol(invert_color=piece.color))
                if piece.color:
                    p.setPen(QColor("#152839"))
                    p.drawText(rect, align, piece.unicode_symbol())
            if square in self.legal:
                if square in self.pieces:
                    p.setPen(QPen(QColor("#146f62"), 3))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(rect.adjusted(3, 3, -3, -3))
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#29796b"))
                    p.drawEllipse(rect.center(), step * 0.12, step * 0.12)
            if square == self._hover or (self.hasFocus() and self._cursor == square):
                p.setPen(QPen(QColor("#f29933"), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rect.adjusted(1.5, 1.5, -1.5, -1.5))
        p.end()
