"""Local settings shared by the desktop calibration and game panels."""

from dataclasses import asdict, dataclass, field, replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import tomllib

import chess

from src.chess_core.engine import EngineConfig
from src.robot.serial_transport import valid_edges, valid_elbow_edges
from src.robot.scara_config import PieceHeights, ScaraConfig, finite_number


@dataclass(frozen=True)
class CameraSettings:
    index: int = 0
    corners: str = ""
    empty_photo: str = ""
    calibrated_index: int | None = None
    min_confidence: float = 0.9
    timeout: float = 5.0
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        for index in (self.index, self.calibrated_index if self.calibrated_index is not None else self.index):
            if type(index) is not int or not 0 <= index <= 32:
                raise ValueError("Номер камеры должен быть целым числом от 0 до 32")
        if not isinstance(self.corners, str) or not isinstance(self.empty_photo, str):
            raise ValueError("Пути к калибровке камеры должны быть строками")
        if not finite_number(self.min_confidence) or not 0 <= self.min_confidence <= 1:
            raise ValueError("Уверенность должна быть от 0 до 1")
        if not finite_number(self.timeout) or self.timeout <= 0 or not isinstance(self.options, dict):
            raise ValueError("Проверьте тайм-аут и настройки камеры")
        opts = self.options
        supported = {
            "align_frames", "compensate_lighting", "enhance_dark_contrast", "fit_start",
            "occupancy_threshold", "motion_threshold", "transition_threshold", "replacement_threshold",
            "stable_frames", "consensus_seconds", "consensus_agreement", "offset", "obstruction_area",
            "keep_unchanged_below",
        }
        unknown = set(opts) - supported
        if unknown:
            raise ValueError(f"Неизвестные параметры камеры {', '.join(sorted(map(str, unknown)))}")
        offset = opts.get("offset", (0, 0))
        if (not isinstance(offset, (list, tuple)) or len(offset) != 2 or
                any(not finite_number(n) or abs(n) > 0.2 for n in offset)):
            raise ValueError("Смещение зоны анализа должно быть в пределах ±0,2 клетки")
        if "offset" in opts:
            object.__setattr__(self, "options", opts | {"offset": tuple(offset)})
        area = opts.get("obstruction_area", 2.75)
        if not finite_number(area) or not 0 < area <= 64:
            raise ValueError("Площадь перекрытия должна быть больше 0 и не больше 64 клеток")
        below = opts.get("keep_unchanged_below")
        if below is not None and (not finite_number(below) or not 0.5 <= below <= 1):
            raise ValueError("Порог сохранения занятости должен быть от 0,5 до 1")
        for key in ("align_frames", "compensate_lighting", "enhance_dark_contrast", "fit_start"):
            if type(opts.get(key, False)) is not bool:
                raise ValueError(f"Недопустимый переключатель камеры {key}")
        for key in ("occupancy_threshold", "motion_threshold", "transition_threshold", "replacement_threshold"):
            if key in opts and (not finite_number(opts[key]) or not 0 < opts[key] < 255):
                raise ValueError(f"Проверьте порог {key}")
        if opts.get("transition_threshold", 8) > opts.get("replacement_threshold", 20):
            raise ValueError("Порог замены должен быть не ниже порога перемещения")
        stable = opts.get("stable_frames", 3)
        if type(stable) is not int or stable < 2:
            raise ValueError("Для устойчивости нужно не меньше двух кадров")
        seconds = opts.get("consensus_seconds", 0.5)
        agreement = opts.get("consensus_agreement", 0.7)
        if not finite_number(seconds) or not 0 <= seconds < self.timeout:
            raise ValueError("Интервал согласия кадров должен быть короче тайм-аута камеры")
        if not finite_number(agreement) or not 0.5 < agreement <= 1:
            raise ValueError("Доля согласных кадров должна быть больше 0,5 и не больше 1")


@dataclass(frozen=True)
class GameSettings:
    mode: str = "screen"
    use_stockfish: bool = False
    robot_color: chess.Color = chess.BLACK
    fen: str = chess.STARTING_FEN
    engine: EngineConfig = field(default_factory=EngineConfig)
    auto_camera: bool = False

    @property
    def uses_arm(self):
        return self.mode in ("robot", "manual_robot")

    @property
    def uses_camera(self):
        return self.mode in ("camera", "robot")

    def __post_init__(self):
        if (self.mode not in ("screen", "robot", "camera", "manual_robot") or not isinstance(self.fen, str)
                or not isinstance(self.engine, EngineConfig)
                or any(type(flag) is not bool for flag in (self.use_stockfish, self.robot_color, self.auto_camera))):
            raise ValueError("Проверьте режим игры, цвет и настройки соперника")


@dataclass(frozen=True)
class WorkbenchSettings:
    arm: ScaraConfig = field(default_factory=ScaraConfig)
    map_path: str = ""
    camera: CameraSettings = field(default_factory=CameraSettings)
    game: GameSettings = field(default_factory=GameSettings)
    jog_speed: float | None = None
    step_mm: float = 1.0
    shoulder_edges: tuple[int, int] | None = None
    elbow_edges: tuple[int, int] | None = None

    def __post_init__(self):
        if self.elbow_edges is not None and not valid_elbow_edges(self.elbow_edges):
            raise ValueError("Неверная калибровка датчика локтя")
        if self.shoulder_edges is not None and not valid_edges(self.shoulder_edges):
            raise ValueError("Неверная калибровка датчика плеча")
        if not isinstance(self.map_path, str) or "\0" in self.map_path:
            raise ValueError("Неверный путь к карте руки")
        if self.jog_speed is not None and (not finite_number(self.jog_speed) or not 5 <= self.jog_speed <= 250):
            raise ValueError("Скорость подвода должна быть от 5 до 250 мм/с")
        if not finite_number(self.step_mm) or not 0.001 <= self.step_mm <= 300:
            raise ValueError("Шаг подвода должен быть от 0,001 до 300 мм")

    @classmethod
    def load(cls, root, path):
        try:
            return cls._load(Path(root), Path(path))
        except (TypeError, KeyError, AttributeError, OverflowError) as error:
            raise ValueError(f"Повреждены поля рабочего профиля. {error}") from error

    @classmethod
    def _load(cls, root, path):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
                raise ValueError("Неизвестная версия рабочего профиля")
            arm = data["arm"]
            arm["piece_heights"] = {
                name: PieceHeights(**values) for name, values in arm.get("piece_heights", {}).items()
            }
            arm["slots"] = {name: tuple(xy) for name, xy in arm.get("slots", {}).items()}
            arm["posts"] = {name: tuple(values) for name, values in arm.get("posts", {}).items()}
            for limits in ("shoulder_limits", "elbow_limits", "wait_xyz"):
                if arm.get(limits) is not None:
                    arm[limits] = tuple(arm[limits])
            game = data.get("game", {})
            game["engine"] = EngineConfig(**game.get("engine", {}))
            return cls(ScaraConfig(**arm), data.get("map_path", ""),
                       CameraSettings(**data.get("camera", {})), GameSettings(**game),
                       data.get("jog_speed"), data.get("step_mm", 1.0),
                       tuple(data["shoulder_edges"]) if data.get("shoulder_edges") is not None else None,
                       tuple(data["elbow_edges"]) if data.get("elbow_edges") is not None else None)

        config = root / "config"
        local = config / "scara.local.toml"
        arm, board_map = ScaraConfig(), ""
        if local.exists():
            arm = ScaraConfig.from_file(local, load_calibration=False)
            with local.open("rb") as file:
                saved_map = tomllib.load(file)["scara"].get("board_calibration")
            if saved_map:
                board_map = str(local.parent / saved_map)
        default_map = root / "data" / "scara-board.json"
        if not board_map and default_map.is_file():
            board_map = str(default_map)
        corners = config / "board.json"
        empty_photo = root / "data" / "empty.png"
        camera = CameraSettings(corners=str(corners) if corners.exists() else "",
                                empty_photo=str(empty_photo) if empty_photo.exists() else "")
        engine = config / "engine.local.toml"
        game = GameSettings(use_stockfish=engine.exists(),
                            engine=EngineConfig.from_file(engine) if engine.exists() else EngineConfig())
        return cls(arm, board_map, camera, game)

    def save(self, path: Path, *, backup=False):
        data = asdict(self)
        data["arm"].pop("board_calibration")
        data["version"] = 1
        content = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        if backup and path.exists():
            previous = path.read_bytes()
            if previous == content:
                return
            _atomic_save(path.with_name(path.name + ".bak.local"), previous)
        _atomic_save(path, content)


def _atomic_save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def top_zero(config):
    if config.z_positive_up and config.upper_z == 0:
        return config

    def convert(z):
        if z is None:
            return None
        return round(z - config.upper_z if config.z_positive_up else config.lower_z - z, 3)

    pieces = {key: replace(v, grip_z=convert(v.grip_z), release_z=convert(v.release_z))
              for key, v in config.piece_heights.items()}
    wait = config.wait_xyz
    return replace(config, z_positive_up=True, min_z=round(config.lower_z - config.upper_z, 3),
                   max_z=0, grip_z=convert(config.grip_z), release_z=convert(config.release_z),
                   travel_z=convert(config.travel_z), piece_heights=pieces,
                   wait_xyz=(*wait[:2], convert(wait[2])) if wait else None)
