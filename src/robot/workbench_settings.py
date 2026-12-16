"""Local settings shared by the desktop calibration and game panels."""

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import tomllib

import chess

from src.chess_core.engine import EngineConfig
from src.robot.scara_config import PieceHeights, ScaraConfig


@dataclass(frozen=True)
class CameraSettings:
    index: int = 0
    corners: str = ""
    empty_photo: str = ""
    calibrated_index: int | None = None
    min_confidence: float = 0.9
    timeout: float = 5.0
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class GameSettings:
    mode: str = "screen"
    use_stockfish: bool = False
    robot_color: chess.Color = chess.BLACK
    fen: str = chess.STARTING_FEN
    engine: EngineConfig = field(default_factory=EngineConfig)
    auto_camera: bool = False


@dataclass(frozen=True)
class WorkbenchSettings:
    arm: ScaraConfig = field(default_factory=ScaraConfig)
    map_path: str = ""
    camera: CameraSettings = field(default_factory=CameraSettings)
    game: GameSettings = field(default_factory=GameSettings)

    @classmethod
    def load(cls, root, path):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("Неизвестная версия рабочего профиля")
            arm = data["arm"]
            arm["piece_heights"] = {
                name: PieceHeights(**values) for name, values in arm.get("piece_heights", {}).items()
            }
            arm["slots"] = {name: tuple(xy) for name, xy in arm.get("slots", {}).items()}
            arm["posts"] = {name: tuple(values) for name, values in arm.get("posts", {}).items()}
            for limits in ("shoulder_limits", "elbow_limits"):
                if arm.get(limits) is not None:
                    arm[limits] = tuple(arm[limits])
            game = data.get("game", {})
            game["engine"] = EngineConfig(**game.get("engine", {}))
            return cls(ScaraConfig(**arm), data.get("map_path", ""),
                       CameraSettings(**data.get("camera", {})), GameSettings(**game))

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

    def save(self, path: Path):
        data = asdict(self)
        data["arm"].pop("board_calibration")
        data["version"] = 1
        path.parent.mkdir(parents=True, exist_ok=True)
        file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary = Path(file.name)
        try:
            with file:
                json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
