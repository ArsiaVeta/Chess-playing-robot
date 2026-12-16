"""Top views of both inverse solutions using measured board coordinates. No USB access."""

from dataclasses import dataclass, replace
from math import cos, degrees, sin

import chess
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from src.robot.scara_geometry import joint_angles


@dataclass(frozen=True)
class Solution:
    branch: int
    joint: tuple[float, float] | None = None
    shoulder: float = 0
    elbow: float = 0
    peak: float = 0
    error: str = ""


def solution(config, target, branch):
    park = replace(config.reference, z=target.z)
    try:
        angle, elbow = joint_angles(target.x, target.y, config.link1, config.link2, branch)
    except ValueError as error:
        return Solution(branch, error=str(error))
    joint = (config.link1 * cos(angle), config.link1 * sin(angle))
    try:
        peak, angle = config.check_joint_path(park, target, branch, 0)
    except ValueError as error:
        return Solution(branch, joint, angle, elbow, error=str(error))
    return Solution(branch, joint, angle, elbow, peak)


class PlanView(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(210, 178)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Нажмите на клетку для сравнения обеих ветвей. Рука останется на месте.")
        self.cells = {}
        self.pose = None

    def set_plan(self, config, calibration, square, pose, bounds):
        self.config, self.calibration = config, calibration
        self.square, self.pose, self.bounds = square, pose, bounds
        self.cells.clear()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            for square, polygon in self.cells.items():
                if polygon.containsPoint(event.position(), Qt.FillRule.OddEvenFill):
                    self.picked.emit(square)
                    return

    def paintEvent(self, event):
        if self.pose is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#16283b"))
        painter.drawRoundedRect(QRectF(self.rect()), 8, 8)
        x0, y0, x1, y1 = self.bounds
        scale = min((self.width() - 34) / (x1 - x0), (self.height() - 38) / (y1 - y0))

        def xy(x, y):
            # The base sits at right in this installation. A 180° rotation
            # preserves handedness (positive joint angles counterclockwise).
            return QPointF(self.width() / 2 - (x - (x0 + x1) / 2) * scale,
                           self.height() / 2 + (y - (y0 + y1) / 2) * scale)

        a, b, c = self.calibration.a1, self.calibration.h1, self.calibration.a8

        def grid(f, r):
            return xy(a.x + ((b.x - a.x) * f + (c.x - a.x) * r) / 7,
                      a.y + ((b.y - a.y) * f + (c.y - a.y) * r) / 7)

        for square in chess.SQUARES:
            col, row = chess.square_file(square), chess.square_rank(square)
            f, r = col - 0.5, row - 0.5
            polygon = QPolygonF([grid(f, r), grid(f + 1, r), grid(f + 1, r + 1), grid(f, r + 1)])
            self.cells[square] = polygon
            color = "#36b9ad" if square == self.square else ("#41596f", "#60798f")[(row + col) % 2]
            painter.setBrush(QColor(color))
            painter.drawPolygon(polygon)
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(QColor("#eaf3fb"))
        for square in (chess.A1, chess.H1, chess.A8, chess.H8):
            box = self.cells[square].boundingRect()
            if box.width() >= 16 and box.height() >= 14:
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, chess.square_name(square))
        origin = xy(0, 0)
        reference = xy(self.config.reference.x, 0)
        target = grid(chess.square_file(self.square), chess.square_rank(self.square))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#91a4b8"), 1, Qt.PenStyle.DotLine))
        painter.drawLine(origin, reference)
        painter.setPen(QPen(QColor("#f8fafa"), 1.5, Qt.PenStyle.DashLine))
        painter.drawLine(reference, target)
        painter.setBrush(QColor("#16283b"))
        painter.setPen(QPen(QColor("#f8fafa"), 1.5))
        painter.drawEllipse(reference, 4, 4)
        for x, y, radius, *_ in self.config.posts.values():
            if not (x0 - radius <= x <= x1 + radius and y0 - radius <= y <= y1 + radius):
                continue
            painter.setPen(QPen(QColor("#ff7886"), 1.5))
            painter.setBrush(QColor(246, 85, 100, 95))
            size = max(3, min(5000, radius * scale))
            painter.drawEllipse(xy(x, y), size, size)
        if self.pose.joint:
            joint = xy(*self.pose.joint)
            for start, end, color in [(origin, joint, "#ff9950"), (joint, target, "#5df1db")]:
                for stroke, width in [("#132438", 10), (color, 6)]:
                    pen = QPen(QColor(stroke), width)
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    painter.setPen(pen)
                    painter.drawLine(start, end)
            painter.setBrush(QColor("#16283b"))
            painter.setPen(QPen(QColor("#fff0cf"), 2))
            painter.drawEllipse(joint, 6, 6)
        painter.setPen(QPen(QColor("#fff0cf"), 2))
        painter.setBrush(QColor("#192b3c"))
        painter.drawEllipse(origin, 9, 9)
        painter.setBrush(QColor("#ff9950"))
        painter.drawEllipse(origin, 2, 2)
        painter.setBrush(QColor("#d83551" if self.pose.error else "#088477"))
        painter.drawEllipse(target, 6, 6)
        painter.end()


class JointView(QWidget):
    picked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self._key = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.selector = QComboBox()
        self.selector.addItems(chess.SQUARE_NAMES)
        self.selector.setAccessibleName("Клетка для сравнения ветвей локтя")
        self.selector.currentIndexChanged.connect(self.picked)
        row.addWidget(QLabel("Клетка"))
        row.addWidget(self.selector)
        row.addStretch()
        self.heading = QLabel()
        row.addWidget(self.heading)
        layout.addLayout(row)
        diagrams = QHBoxLayout()
        self.columns = []
        for branch in (-1, 1):
            column = QVBoxLayout()
            title = QLabel()
            title.setObjectName("title")
            view = PlanView()
            view.picked.connect(self.picked)
            view.setAccessibleName(f"Вид сверху для ветви B{branch}")
            details = QLabel()
            details.setWordWrap(True)
            details.setTextFormat(Qt.TextFormat.PlainText)
            details.setAlignment(Qt.AlignmentFlag.AlignTop)
            column.addWidget(title)
            column.addWidget(view, 1)
            column.addWidget(details)
            diagrams.addLayout(column, 1)
            self.columns.append((title, view, details))
        layout.addLayout(diagrams, 1)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)

    def show_cell(self, config, calibration, square, active_branch):
        key = (config, calibration, square, active_branch)
        if key == self._key:
            return
        self._key = key
        with QSignalBlocker(self.selector):
            self.selector.setCurrentIndex(square)
        target = replace(calibration.square(square), z=config.travel_z).rounded()
        self.heading.setText(f"Из референса  ·  X {target.x:g}    Y {target.y:g}    Z {target.z:g} мм")
        choices = [solution(config, target, b) for b in (-1, 1)]
        points = [(0, 0), (config.reference.x, 0), *(s.joint for s in choices if s.joint)]
        a, b, c = calibration.a1, calibration.h1, calibration.a8
        for u in (-0.5 / 7, 7.5 / 7):
            for v in (-0.5 / 7, 7.5 / 7):
                points.append((a.x + (b.x - a.x) * u + (c.x - a.x) * v,
                               a.y + (b.y - a.y) * u + (c.y - a.y) * v))
        xs, ys = zip(*points)
        bounds = min(xs), min(ys), max(xs), max(ys)
        for pose, (title, view, details) in zip(choices, self.columns):
            view.set_plan(config, calibration, square, pose, bounds)
            status = "путь закрыт" if pose.error else "по расчёту"
            chosen = not pose.error and active_branch == pose.branch
            if chosen:
                status = "выбрана для подхода"
            title.setText(f"B{pose.branch}  ·  {status}")
            title.setStyleSheet("color: #dc5163" if pose.error else "color: #0eab91" if chosen else "")
            lines = []
            if pose.joint:
                lines.append(f"Плечо {degrees(pose.shoulder):+z.1f}°   ·   Локоть {degrees(pose.elbow):+z.1f}°")
            lines.append(pose.error or f"Макс. отклонение плеча {degrees(pose.peak):.1f}°")
            details.setText("\n".join(lines))
        notes = ["Вид сверху. Оранжевое звено идёт от основания, бирюзовое — к захвату. "
                 "Пунктир ведёт от референса до клетки. Выбор клетки не двигает руку."]
        if config.posts:
            notes.append("Красные круги обозначают зоны стоек.")
        if not (config.shoulder_limits and config.elbow_limits and config.posts):
            notes.append("Учтены только заданные ограничения. Проверьте пределы суставов и стойки.")
        if active_branch is not None:
            notes.append(f"Для подхода из текущей позы выбрана B{active_branch}.")
        self.note.setText(" ".join(notes))
