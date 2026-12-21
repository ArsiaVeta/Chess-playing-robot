"""Coordinate calibration for the current SCARA firmware."""

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from sys import float_info
import tomllib

import chess
import numpy as np

from src.robot.scara_geometry import check_joint_path


def finite_number(value):
    return type(value) in (float, int) and abs(value) <= float_info.max


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float

    def rounded(self):
        if not all(map(finite_number, (self.x, self.y, self.z))):
            raise ValueError("Coordinates must be finite numbers")
        return Point(round(self.x, 3), round(self.y, 3), round(self.z, 3))


CALIBRATION_SQUARES = ("a1", "h1", "a8")
DEFAULT_LINK_LENGTHS = (153.0, 161.0)
FIRMWARE_Z_MIN, FIRMWARE_Z_MAX = -140.0, 210.0
MIN_SPEED, MAX_SPEED = 5.0, 250.0


@dataclass(frozen=True)
class BoardCalibration:
    a1: Point
    h1: Point
    a8: Point
    samples: tuple[tuple[str, Point], ...] = ()
    local_xy: bool = False
    z_reference: str | None = None

    @property
    def local_z(self):
        return self.z_reference is not None

    def z_offset(self, square):
        if not self.local_z:
            return 0.0
        return self.square(square).z - dict(self.samples)[self.z_reference].z

    @property
    def anchors(self):
        points = dict(self.samples) if self.samples else {k: getattr(self, k) for k in CALIBRATION_SQUARES}
        # Editing a loaded map must keep the original height datum first.
        if self.local_z:
            return {self.z_reference: points[self.z_reference], **points}
        return points

    def map_data(self):
        data = {"version": 1, "anchors": {k: asdict(v) for k, v in self.anchors.items()}}
        if self.samples:
            data.update(version=2, local_xy=self.local_xy)
            if self.local_z:
                data.update(version=3, local_z=True, z_reference=self.z_reference)
        return data

    @staticmethod
    def _validate(points):
        for point in points:
            if not isinstance(point, Point):
                raise ValueError("Для калибровки нужны три точки XYZ")
            for value in (point.x, point.y, point.z):
                if not finite_number(value) or abs(value) > 20000:
                    raise ValueError("Координаты опорных точек должны быть конечными числами")

    def __post_init__(self):
        self._validate((self.a1, self.h1, self.a8))
        if self.local_z and (not self.local_xy or not isinstance(self.z_reference, str)
                             or self.z_reference not in dict(self.samples)):
            raise ValueError("Для поправок XYZ нужна измеренная базовая клетка Z")
        ux, uy = self.h1.x - self.a1.x, self.h1.y - self.a1.y
        vx, vy = self.a8.x - self.a1.x, self.a8.y - self.a1.y
        if abs(ux * vy - uy * vx) <= math.hypot(ux, uy) * math.hypot(vx, vy) * 1e-6:
            raise ValueError("Замеры XY должны задавать плоскость доски и не лежать на одной прямой")

    @classmethod
    def fit(cls, anchors, *, local_xy=False, local_z=False):
        if type(local_z) is not bool or (local_z and local_xy is not True):
            raise ValueError("Поправка Z требует локальных поправок XY")
        if type(local_xy) is not bool or not isinstance(anchors, dict) or not anchors.keys() <= set(chess.SQUARE_NAMES):
            raise ValueError("Неверные параметры карты или название клетки")
        if len(anchors) < 3:
            raise ValueError("Запишите опорные точки минимум на трёх клетках")
        cls._validate(anchors.values())
        if len({(p.x, p.y) for p in anchors.values()}) != len(anchors):
            raise ValueError("Разные клетки имеют одинаковые XY. Проверьте замеры.")
        if set(anchors) == set(CALIBRATION_SQUARES) and not local_xy:
            return cls(**anchors)
        samples = tuple(sorted(anchors.items()))
        design, xyz = [], []
        for name, point in samples:
            square = chess.parse_square(name)
            design.append([1, chess.square_file(square), chess.square_rank(square)])
            xyz.append([point.x, point.y, point.z])
        coefficients, _, rank, _ = np.linalg.lstsq(design, xyz, rcond=None)
        if rank < 3:
            raise ValueError("Клетки лежат на одной прямой. Добавьте клетку вне этой линии.")
        corners = np.array([[1, 0, 0], [1, 7, 0], [1, 0, 7]]) @ coefficients
        result = cls(*(Point(*row) for row in corners.round(10).tolist()), samples=samples, local_xy=local_xy,
                     z_reference=next(iter(anchors)) if local_z else None)
        if local_xy:
            # Reject a folded grid before it can reach the motion planner.
            grid = np.array([[p.x, p.y] for p in map(result.square, chess.SQUARES)]).reshape(8, 8, 2)
            along, across = np.diff(grid, axis=1), np.diff(grid, axis=0)
            orientation = np.linalg.det(coefficients[1:, :2])
            for u in (along[:-1], along[1:]):
                for v in (across[:, :-1], across[:, 1:]):
                    area = u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]
                    if np.any(area * orientation <= 0):
                        raise ValueError("Локальные поправки меняют порядок клеток. Проверьте замеры.")
        return result

    def square(self, square):
        return self.at(chess.square_file(square), chess.square_rank(square))

    def at(self, column, row):
        point = self.plane(column, row)
        if not self.local_xy or not self.samples:
            return point
        # Interpolate residuals, keeping the global tilt and the measured XY at anchors.
        dx = dy = dz = total = 0.0
        for name, measured in self.samples:
            square = chess.parse_square(name)
            x, y = chess.square_file(square), chess.square_rank(square)
            distance2 = (column - x)**2 + (row - y)**2
            if not distance2:
                return measured if self.local_z else Point(measured.x, measured.y, point.z)
            fitted = self.plane(x, y)
            dx += (measured.x - fitted.x) / distance2
            dy += (measured.y - fitted.y) / distance2
            if self.local_z:
                dz += (measured.z - fitted.z) / distance2
            total += 1 / distance2
        return Point(point.x + dx / total, point.y + dy / total, point.z + dz / total)

    def plane(self, column, row):
        return Point(
            self.a1.x + (self.h1.x - self.a1.x) * column / 7 + (self.a8.x - self.a1.x) * row / 7,
            self.a1.y + (self.h1.y - self.a1.y) * column / 7 + (self.a8.y - self.a1.y) * row / 7,
            self.a1.z + (self.h1.z - self.a1.z) * column / 7 + (self.a8.z - self.a1.z) * row / 7,
        )

    @classmethod
    def from_file(cls, path, *, for_hardware=False, config=None):
        path = Path(path)
        with path.open(encoding="utf-8-sig") as file:
            data = json.load(file)
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] not in (1, 2, 3):
            raise ValueError("Неизвестный формат калибровки доски")
        if for_hardware and (data.get("source", "usb") != "usb" or path.name.lower().endswith(".emulator.json")):
            raise ValueError("Для движения нужна карта, записанная на реальной руке.")
        if "link_lengths_mm" in data:
            lengths = data["link_lengths_mm"]
            if (not isinstance(lengths, list) or len(lengths) != 2 or
                    not all(finite_number(n) and 0.001 <= n <= 9999 for n in lengths)):
                raise ValueError("В карте неверно указаны длины звеньев")
            if config is not None and lengths != [config.link1, config.link2]:
                raise ValueError(f"Карта рассчитана для звеньев {lengths[0]:g} и {lengths[1]:g} мм. "
                                 "Сверьте длины с профилем или заново запишите точки.")
        try:
            raw = data["anchors"]
            if not isinstance(raw, dict):
                raise ValueError("В карте отсутствует список замеров")
            if data["version"] == 1:
                return cls(**{name: Point(**raw[name]) for name in CALIBRATION_SQUARES})
            xyz = data["version"] == 3
            if xyz:
                base = data.get("z_reference")
                if data.get("local_z") is not True or not isinstance(base, str) or base not in raw:
                    raise ValueError("Проверьте базовую клетку Z в карте XYZ")
                raw = {base: raw[base], **raw}
            return cls.fit({name: Point(**point) for name, point in raw.items()},
                           local_xy=data["local_xy"], local_z=xyz)
        except (KeyError, TypeError) as error:
            raise ValueError("В карте нужны замеры клеток с полями x, y, z и параметры расчёта") from error


@dataclass(frozen=True)
class PieceHeights:
    height: float | None = None
    grip_z: float | None = None
    release_z: float | None = None


@dataclass(frozen=True)
class ScaraConfig:
    port: str = "COM3"
    baudrate: int = 9600
    timeout: float = 60.0
    boot_delay: float = 2.0
    link1: float = DEFAULT_LINK_LENGTHS[0]
    link2: float = DEFAULT_LINK_LENGTHS[1]
    square_size: float = 35.0
    axis_to_rank8: float = 35.0
    travel_z: float = 0.0
    grip_z: float = -83.0
    release_z: float = -80.0
    speed: float = 50.0
    slots: dict[str, tuple[float, float]] = field(default_factory=dict)
    board_calibration: BoardCalibration | None = None
    min_z: float | None = None
    grip_angle: int | None = None
    open_angle: int | None = None
    piece_heights: dict[str, PieceHeights] = field(default_factory=dict)
    clearance: float = 2.0
    reserve: dict[str, str] = field(default_factory=dict)
    shoulder_limits: tuple[float, float] | None = None
    elbow_limits: tuple[float, float] | None = None
    posts: dict[str, tuple[float, float, float] | tuple[float, float, float, str]] = field(default_factory=dict)
    max_z: float | None = None
    z_positive_up: bool = True
    wait_xyz: tuple[float, float, float] | None = None
    wait_branch: int | None = None
    rehome_after_move: bool = False

    def __post_init__(self):
        if type(self.rehome_after_move) is not bool:
            raise ValueError("Проверьте настройку поиска после хода")
        if self.wait_branch is not None and (
            self.wait_xyz is None or type(self.wait_branch) is not int or self.wait_branch not in (-1, 1)
        ):
            raise ValueError("Проверьте ветвь локтя точки ожидания")
        if self.wait_xyz is not None:
            if not isinstance(self.wait_xyz, tuple) or len(self.wait_xyz) != 3:
                raise ValueError("Для точки ожидания нужны три координаты XYZ")
            self.check_point(Point(*self.wait_xyz))
        for name in ("piece_heights", "slots", "reserve", "posts"):
            if not isinstance(getattr(self, name), dict):
                raise ValueError(f"В поле {name} нужен словарь значений")
        if self.board_calibration is not None and not isinstance(self.board_calibration, BoardCalibration):
            raise ValueError("Неверный формат карты руки")
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("Specify a serial port")
        if isinstance(self.baudrate, bool) or not isinstance(self.baudrate, int) or self.baudrate <= 0:
            raise ValueError("baudrate must be a positive integer")
        for name in ("timeout", "boot_delay", "link1", "link2", "square_size",
                     "axis_to_rank8", "travel_z", "grip_z", "release_z", "speed", "clearance"):
            value = getattr(self, name)
            if not finite_number(value):
                raise ValueError(f"{name} must be a finite number")
        if min(self.timeout, self.link1, self.link2, self.square_size) <= 0:
            raise ValueError("Lengths and timeout must be positive")
        if not MIN_SPEED <= self.speed <= MAX_SPEED:
            raise ValueError("Скорость должна быть от 5 до 250 мм/с")
        for name in ("link1", "link2"):
            length = round(getattr(self, name), 3)
            if not 0.001 <= length <= 9999:
                raise ValueError("Длина звена должна быть в диапазоне от 0,001 до 9999 мм")
            object.__setattr__(self, name, length)
        if self.boot_delay < 0 or self.clearance < 0:
            raise ValueError("Задержка подключения и запас высоты должны быть неотрицательными")
        if type(self.z_positive_up) is not bool:
            raise ValueError("Укажите направление подъёма по Z")
        for value in (self.min_z, self.max_z):
            if value is not None and not finite_number(value):
                raise ValueError("Пределы координаты Z должны быть конечными числами")
        if not FIRMWARE_Z_MIN <= self.lower_z <= 0 <= self.upper_z <= FIRMWARE_Z_MAX:
            raise ValueError("Диапазон Z должен включать 0 и лежать в пределах от −140 до +210 мм")
        if not self._valid_piece_z(self.grip_z, self.release_z):
            raise ValueError("Z захвата и отпускания должны быть ниже Z переноса. Проверьте направление и пределы Z")
        for angle in (self.grip_angle, self.open_angle):
            if angle is not None and (type(angle) is not int or not 0 <= angle <= 180):
                raise ValueError("Угол серво должен быть целым числом от 0 до 180°")
        if self.grip_angle is not None and self.grip_angle == self.open_angle:
            raise ValueError("Углы открытия и закрытия должны отличаться")
        for symbol, profile in self.piece_heights.items():
            if symbol not in chess.PIECE_SYMBOLS[1:] or not isinstance(profile, PieceHeights):
                raise ValueError("Профиль высот должен относиться к типу шахматной фигуры")
            for value in (profile.height, profile.grip_z, profile.release_z):
                if value is not None and not finite_number(value):
                    raise ValueError(f"{symbol}: высоты должны быть конечными числами")
            if profile.height is not None and profile.height <= 0:
                raise ValueError(f"{symbol}: высота фигуры должна быть положительной")
            pick, drop = self.piece_z(chess.Piece.from_symbol(symbol))
            if not self._valid_piece_z(pick, drop):
                raise ValueError(f"{symbol}: проверьте высоты захвата и отпускания относительно диапазона Z")
        occupied = {}
        for name, xy in self.slots.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(xy, (list, tuple)) or len(xy) != 2:
                raise ValueError("Each slot needs a name and [x, y] coordinates")
            point = Point(*xy, self.grip_z).rounded()
            self.check_point(point)
            if point in occupied:
                raise ValueError(f"Слоты «{occupied[point]}» и «{name}» имеют одинаковые координаты")
            occupied[point] = name
        for name, symbol in self.reserve.items():
            if name not in self.slots or symbol not in (*"PNBRQK", *"pnbrqk"):
                raise ValueError("Резервная фигура должна быть привязана к известному слоту")
        for label, limits, bound in (("Плечо", self.shoulder_limits, 360), ("Локоть", self.elbow_limits, 180)):
            if limits is not None and (not isinstance(limits, (list, tuple)) or len(limits) != 2 or not all(
                finite_number(value) for value in limits
            ) or not -bound <= limits[0] <= 0 <= limits[1] <= bound or limits[0] == limits[1]):
                raise ValueError(f"{label}: введите возрастающий диапазон углов, включающий 0°")
        for name, post in self.posts.items():
            if (not isinstance(name, str) or not name.strip() or not isinstance(post, (list, tuple))
                    or len(post) not in (3, 4) or not all(finite_number(value) for value in post[:3])
                    or post[2] <= 0 or (len(post) == 4 and post[3] not in ("both", "first", "second"))):
                raise ValueError("Стойке нужны имя, координаты X/Y и положительный радиус с зазором")

    @classmethod
    def from_file(cls, path: str | Path, *, load_calibration=True, for_hardware=False):
        path = Path(path)
        with path.open("rb") as file:
            data = tomllib.load(file)
        if not isinstance(data.get("scara"), dict) or not isinstance(data.get("pieces", {}), dict):
            raise ValueError("Проверьте разделы [scara] и [pieces] в настройках")
        options = dict(data["scara"])
        calibration_path = options.pop("board_calibration", None)
        try:
            profiles = {name: PieceHeights(**values) for name, values in data.get("pieces", {}).items()}
            config = cls(**options, slots=data.get("slots", {}), piece_heights=profiles,
                         reserve=data.get("reserve", {}), posts=data.get("posts", {}))
        except TypeError as error:
            raise ValueError(f"Некорректные поля калибровки SCARA. {error}") from error
        if calibration_path is not None:
            if not isinstance(calibration_path, str) or not calibration_path.strip():
                raise ValueError("board_calibration должен содержать путь к JSON")
            if load_calibration:
                calibration = BoardCalibration.from_file(path.parent / calibration_path,
                                                         for_hardware=for_hardware, config=config)
                return replace(config, board_calibration=calibration)
        return config

    def reserve_pieces(self):
        return {name: chess.Piece.from_symbol(piece) for name, piece in self.reserve.items()}

    @property
    def has_mechanical_limits(self):
        return bool(self.shoulder_limits or self.elbow_limits or self.posts)

    def check_joint_path(self, start, end, branch, start_shoulder=None):
        self.check_segment(start, end)
        return check_joint_path((start, end), self.link1, self.link2, branch, start_shoulder=start_shoulder,
                                shoulder_limits=self.shoulder_limits, elbow_limits=self.elbow_limits,
                                posts=self.posts)

    @property
    def lower_z(self):
        return min(0.0, self.grip_z, self.release_z, self.travel_z) if self.min_z is None else self.min_z

    @property
    def upper_z(self):
        return max(0.0, self.grip_z, self.release_z, self.travel_z) if self.max_z is None else self.max_z

    def z_height(self, z):
        return z if self.z_positive_up else -z

    def _valid_piece_z(self, grip, release):
        return (
            all(self.lower_z <= z <= self.upper_z for z in (grip, release, self.travel_z))
            and self.z_height(grip) <= self.z_height(release) < self.z_height(self.travel_z)
        )

    def piece_z(self, piece):
        profile = self.piece_heights.get(piece.symbol().lower())
        return (
            self.grip_z if profile is None or profile.grip_z is None else profile.grip_z,
            self.release_z if profile is None or profile.release_z is None else profile.release_z,
        )

    @property
    def reference(self):
        return Point(round(self.link1 + self.link2, 3), 0.0, 0.0)

    def square(self, square, z):
        if isinstance(square, bool) or not isinstance(square, int) or square not in chess.SQUARES:
            raise ValueError("Invalid chess square")
        if self.board_calibration is not None:
            point = self.board_calibration.square(square)
            if self.board_calibration.local_z:
                z = self.corrected_z(z, self.board_calibration.z_offset(square))
            return Point(point.x, point.y, z)
        return Point((3.5 - chess.square_file(square)) * self.square_size,
                     (7 - chess.square_rank(square)) * self.square_size + self.axis_to_rank8, z)

    def corrected_z(self, z, offset):
        result = round(z + offset, 3)
        if not self.lower_z <= result <= self.upper_z or self.z_height(result) >= self.z_height(round(self.travel_z, 3)):
            raise ValueError(f"Z с поправкой {result:g} мм выходит за пределы или достигает высоты переноса")
        return result

    def slot(self, name, z):
        if name not in self.slots:
            raise ValueError(f"No physical coordinates for slot {name!r}")
        return Point(*self.slots[name], z)

    def check_point(self, point):
        values = (point.x, point.y, point.z)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Coordinates must be finite numbers")
        radius = math.hypot(point.x, point.y)
        if not abs(self.link1 - self.link2) + 1e-6 <= radius <= self.link1 + self.link2 + 1e-6:
            raise ValueError(f"Point outside SCARA workspace: {point}")
        if not self.lower_z <= point.z <= self.upper_z:
            raise ValueError(f"Point outside configured heights: {point}")

    def check_segment(self, start, end):
        self.check_point(start)
        self.check_point(end)
        dx, dy = end.x - start.x, end.y - start.y
        length_squared = dx * dx + dy * dy
        if length_squared:
            fraction = max(0.0, min(1.0, -(start.x * dx + start.y * dy) / length_squared))
            radius = math.hypot(start.x + fraction * dx, start.y + fraction * dy)
            if radius < abs(self.link1 - self.link2) + 1e-6:
                raise ValueError("Straight path crosses the inner unreachable workspace")
