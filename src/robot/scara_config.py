"""Coordinate calibration for the current SCARA firmware."""

from dataclasses import dataclass, field
import math
from pathlib import Path
import tomllib

import chess


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class ScaraConfig:
    port: str = "COM3"
    baudrate: int = 9600
    timeout: float = 60.0
    boot_delay: float = 2.0
    link1: float = 153.0
    link2: float = 161.0
    square_size: float = 35.0
    axis_to_rank8: float = 35.0
    travel_z: float = 0.0
    grip_z: float = -83.0
    release_z: float = -80.0
    speed: float = 20.0
    slots: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("Specify a serial port")
        if isinstance(self.baudrate, bool) or not isinstance(self.baudrate, int) or self.baudrate <= 0:
            raise ValueError("baudrate must be a positive integer")
        for name in ("timeout", "boot_delay", "link1", "link2", "square_size",
                     "axis_to_rank8", "travel_z", "grip_z", "release_z", "speed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if min(self.timeout, self.link1, self.link2, self.square_size) <= 0 or self.speed < 5:
            raise ValueError("Lengths and timeout must be positive; speed must be at least 5 mm/s")
        if self.boot_delay < 0 or not -140 <= self.grip_z < self.release_z < self.travel_z <= 210:
            raise ValueError("Expected -140 <= grip_z < release_z < travel_z <= 210")
        # G92 in the current firmware sets INITIAL_Z = 0.
        if self.travel_z != 0:
            raise ValueError("travel_z must match INITIAL_Z=0 in the current firmware")
        for name, xy in self.slots.items():
            if not isinstance(name, str) or not name or len(xy) != 2:
                raise ValueError("Each slot needs a name and [x, y] coordinates")
            self.check_point(Point(*xy, self.grip_z))

    @classmethod
    def from_file(cls, path: str | Path):
        with Path(path).open("rb") as file:
            data = tomllib.load(file)
        return cls(**data["scara"], slots=data.get("slots", {}))

    @property
    def reference(self):
        return Point(self.link1 + self.link2, 0.0, 0.0)

    def square(self, square, z):
        if isinstance(square, bool) or not isinstance(square, int) or square not in chess.SQUARES:
            raise ValueError("Invalid chess square")
        return Point((3.5 - chess.square_file(square)) * self.square_size,
                     (7 - chess.square_rank(square)) * self.square_size + self.axis_to_rank8, z)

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
        if not self.grip_z <= point.z <= self.travel_z:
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
