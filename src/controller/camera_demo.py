"""Play on a camera-observed board, moving the robot's pieces by hand."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import tomllib

import chess
import cv2

from src.chess_core.engine import EngineConfig, StockfishEngine
from src.chess_core.game import ChessGame
from src.controller.game_controller import GameController, GameState
from src.robot.arm import MovePiece, PlaceReservePiece, RemovePiece
from src.robot.mock_arm import MockArm
from src.robot.move_planner import MovePlan
from src.vision.board_transform import CONFIG_PATH
from src.vision.board_vision import BoardVision
from src.vision.live_frames import LiveCameraFrames


class ManualRobotTurn:
    """Synchronize the mock with the game and wait for the physical move."""

    def __init__(self, game, arm, *, prompt=input, output=print):
        self.game = game
        self.arm = arm
        self.prompt = prompt
        self.output = output

    def before(self, plan: MovePlan) -> None:
        # A confirmed human move has changed the game, but not the virtual arm.
        self.arm.pieces = dict(self.game.board.piece_map())
        self.output(f"Ответ робота: {plan.move.uci()} ({self.game.board.san(plan.move)})")
        for action in plan.actions:
            if isinstance(action, MovePiece):
                self.output(f"Переставьте {chess.square_name(action.source)} -> {chess.square_name(action.target)}")
            elif isinstance(action, RemovePiece):
                self.output(f"Уберите фигуру с {chess.square_name(action.square)} в слот {action.slot}")
            elif isinstance(action, PlaceReservePiece):
                self.output(f"Поставьте {action.piece.symbol()} из {action.slot} на {chess.square_name(action.target)}")

    def after(self, plan: MovePlan) -> None:
        self.prompt("Выполните все действия на доске и уберите руки. Enter — проверить кадр: ")


def run_session(controller, *, prompt=input, output=print) -> int:
    while controller.state not in (GameState.ERROR, GameState.FINISHED):
        if controller.state is GameState.VERIFY_ROBOT:
            message = "Уберите руки. Enter — повторить проверку хода робота, q — выход: "
        elif not controller.has_reference:
            message = "Расставьте начальную позицию и уберите руки. Enter — начать, q — выход: "
        else:
            message = "Сделайте ход и уберите руки. Enter — получить кадр, q — выход: "
        if prompt(message).strip().lower() == "q":
            return 0
        controller.step()
        output(str(controller.game.board))
        output(f"Состояние: {controller.state.value}")
        if controller.last_observation_timeout:
            output(f"Ожидание кадра истекло: {controller.last_observation_timeout}")
        elif controller.last_detection is not None:
            detection = controller.last_detection
            output(f"{detection.status.value}: {detection.reason}")
            if detection.candidates:
                output("Кандидаты: " + ", ".join(move.uci() for move in detection.candidates))
    if controller.state is GameState.ERROR:
        output(f"Ошибка: {controller.error}")
        return 1
    output(f"Партия завершена: {controller.game.outcome.result()}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--calibration", type=Path, default=CONFIG_PATH)
    parser.add_argument("--empty", required=True, type=Path, help="Снимок пустой доски при той же калибровке")
    parser.add_argument("--engine-config", type=Path, default=Path("config/engine.local.toml"))
    parser.add_argument("--vision-config", type=Path, help="TOML с таблицей [vision] параметров BoardVision")
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--observation-timeout", type=float, default=10.0)
    parser.add_argument("--robot-color", choices=("white", "black"), default="black")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        game = ChessGame(args.fen)
        if not game.board.is_valid():
            raise ValueError("Некорректная шахматная позиция")
        if not 0 <= args.min_confidence <= 1:
            raise ValueError("min-confidence должен быть от 0 до 1")
        engine_config = EngineConfig.from_file(args.engine_config)
        options = {}
        if args.vision_config is not None:
            with args.vision_config.open("rb") as file:
                options = tomllib.load(file)["vision"]
        arm = MockArm(game.board)
        manual = ManualRobotTurn(game, arm)
        with ExitStack() as stack:
            engine = stack.enter_context(StockfishEngine(engine_config))
            source = stack.enter_context(LiveCameraFrames(args.camera))
            vision = BoardVision.from_files(source, args.calibration, args.empty, **options)
            stack.callback(vision.close)
            controller = GameController(
                game, vision, engine, arm,
                robot_color=args.robot_color == "white",
                capture_slots=tuple(f"capture-{i}" for i in range(1, 33)),
                min_confidence=args.min_confidence,
                observation_timeout=args.observation_timeout,
                before_robot_move=manual.before, after_robot_move=manual.after,
            )
            print(f"Порог confidence: {args.min_confidence}; ожидание: {args.observation_timeout} с")
            return run_session(controller)
    except (KeyboardInterrupt, EOFError):
        print("\nДемонстрация остановлена.")
        return 0
    except (OSError, ValueError, TypeError, KeyError, cv2.error) as error:
        print(f"Ошибка запуска: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
