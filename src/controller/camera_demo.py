"""Play on a camera-observed board, moving the robot's pieces by hand."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path
import sys
import tomllib

import chess
import cv2

from src.chess_core.engine import EngineConfig, StockfishEngine
from src.chess_core.game import ChessGame
from src.chess_core.move_detector import detect_move_from_comparison
from src.controller.game_controller import GameController, GameState
from src.robot.arm import MovePiece, PlaceReservePiece, RemovePiece
from src.robot.mock_arm import MockArm
from src.robot.move_planner import MovePlan
from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import SerialTransport
from src.vision.board_transform import CONFIG_PATH, load_calibration, load_warped_board, warp_board
from src.vision.board_vision import BoardVision
from src.vision.camera import VideoSource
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


class RecordedReply:
    def __init__(self, move: str) -> None:
        self.move = chess.Move.from_uci(move)

    def choose_move(self, board: chess.Board) -> chess.Move:
        if self.move not in board.legal_moves:
            raise ValueError(f"Ход из записи {self.move.uci()} невозможен в текущей позиции")
        return self.move


class RecordedRobotTurn(ManualRobotTurn):
    def __init__(self, game, arm, video: VideoSource, reply_at: float, *, prompt=input, output=print):
        super().__init__(game, arm, prompt=prompt, output=output)
        self.video = video
        self.reply_at = reply_at

    def after(self, plan: MovePlan) -> None:
        self.prompt(f"Enter — проверить записанный ответ с {self.reply_at:g} с: ")
        self.video.advance_to(self.reply_at)


def run_session(controller, *, prompt=input, output=print, video: VideoSource | None = None) -> int:
    if video is None:
        return run_live_session(controller, output=output)

    while controller.state not in (GameState.ERROR, GameState.FINISHED):
        message = "Enter — проверить начальную позицию, q — выход: "
        if controller.state is GameState.VERIFY_ROBOT:
            message = "Enter — повторить проверку записанного ответа, q — выход: "
        elif controller.has_reference:
            message = "Enter — продолжить чтение записи, q — выход: "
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
        if (
            controller.state in (GameState.WAIT_HUMAN, GameState.FINISHED)
            and controller.game.history
            and controller.game.turn != controller.robot_color
        ):
            output("Подтверждённые ходы: " + " ".join(move.uci() for move in controller.game.history))
            return 0
        if video.exhausted and controller.state is not GameState.ERROR:
            output("Видео закончилось до подтверждения ответа робота.")
            return 1
    if controller.state is GameState.ERROR:
        output(f"Ошибка: {controller.error}")
        return 1
    output(f"Партия завершена: {controller.game.outcome.result()}")
    return 0


def run_live_session(controller: GameController, *, output=print) -> int:
    output("Ctrl+C — остановить демо.")
    last_message = None
    history_size = len(controller.game.history)
    while controller.state not in (GameState.ERROR, GameState.FINISHED):
        if not controller.has_reference:
            message = "Ожидаю начальную расстановку. Расставьте фигуры и уберите руки."
        elif controller.state is GameState.VERIFY_ROBOT:
            message = "Ожидаю подтверждение ответа робота по камере."
        else:
            message = "Ожидаю ход человека. Сделайте ход и уберите руки."
        if message != last_message:
            output(message)
            last_message = message

        controller.step()
        history = controller.game.history
        for move in history[history_size:]:
            output(f"Подтверждён ход {move.uci()}.")
        history_size = len(history)

    if controller.state is GameState.ERROR:
        output(f"Ошибка: {controller.error}")
        return 1
    output(f"Партия завершена: {controller.game.outcome.result()}")
    return 0


def run_experimental_replay(controller: GameController, video: VideoSource, *, output=print) -> int:
    history_size = len(controller.game.history)
    reply_end = history_size + (1 if controller.game.turn == controller.robot_color else 2)
    replay_end = reply_end + 1
    while True:
        state = controller.step(execute_robot=len(controller.game.history) < reply_end)
        if state is GameState.ERROR:
            output(f"Ошибка: {controller.error}")
            return 1
        if len(controller.game.history) == replay_end:
            output("Подтверждённые ходы: " + " ".join(move.uci() for move in controller.game.history))
            return 0
        if video.exhausted or state is GameState.FINISHED:
            stage = "ответ робота" if len(controller.game.history) < reply_end else "следующий ход человека"
            output(f"Запись закончилась. Не подтверждён {stage}.")
            return 1


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    input_source = parser.add_mutually_exclusive_group()
    input_source.add_argument("--camera", type=int, default=0)
    input_source.add_argument("--video", type=Path, help="Запись одного хода и ответа робота")
    parser.add_argument(
        "--experimental-vision", action="store_true",
        help="Без пауз проверить запись с пробным детектором, включая ход человека после ответа робота",
    )
    parser.add_argument("--calibration", type=Path, default=CONFIG_PATH)
    empty_source = parser.add_mutually_exclusive_group(required=True)
    empty_source.add_argument("--empty", type=Path, help="Снимок пустой доски")
    empty_source.add_argument("--empty-video", type=Path, help="Запись пустой доски")
    parser.add_argument("--empty-calibration", type=Path, help="Калибровка эталона при другом ракурсе")
    parser.add_argument("--empty-at", type=float, help="Время кадра пустой доски в секундах, по умолчанию 0")
    parser.add_argument("--recorded-reply", help="Ход робота, показанный на записи, в нотации UCI")
    parser.add_argument(
        "--reply-at", type=float,
        help="Отметка готового ответа. В пробном режиме без неё видео читается последовательно.",
    )
    parser.add_argument("--engine-config", type=Path, default=Path("config/engine.local.toml"))
    parser.add_argument("--vision-config", type=Path, help="TOML с таблицей [vision] параметров BoardVision")
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--observation-timeout", type=float, default=10.0)
    parser.add_argument("--robot-color", choices=("white", "black"), default="black")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--arm", choices=("mock", "emulator", "scara"), default="mock")
    parser.add_argument("--scara-config", type=Path, default=Path("config/scara.local.toml"))
    parser.add_argument("--confirm-reference", action="store_true",
                        help="Подтверждение ручной установки руки в исходную позу G92")
    return parser


def vision_from_inputs(source, args, options):
    if args.empty_video is None and args.empty_calibration is None:
        return BoardVision.from_files(source, args.calibration, args.empty, **options)

    corners, image_size = load_calibration(args.calibration)
    reference_corners, reference_size = load_calibration(args.empty_calibration or args.calibration)
    if args.empty_video is None:
        reference = load_warped_board(args.empty, reference_corners, reference_size)
    else:
        with VideoSource(args.empty_video) as empty_source:
            empty_source.advance_to(0.0 if args.empty_at is None else args.empty_at)
            frame = empty_source.read()
        if frame is None:
            raise ValueError("На указанном времени нет кадра пустой доски")
        if frame.image.shape[1::-1] != reference_size:
            raise ValueError("Размер кадра пустой доски не совпадает с её калибровкой")
        reference = warp_board(frame.image, reference_corners)
    return BoardVision(source, corners, image_size, reference, **options)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.experimental_vision and args.video is None:
        parser.error("--experimental-vision используется с --video")
    if args.video is not None and args.recorded_reply is None:
        parser.error("--video требует --recorded-reply")
    if args.video is not None and not args.experimental_vision and args.reply_at is None:
        parser.error("--video без --experimental-vision требует --reply-at")
    if args.video is None and (args.recorded_reply is not None or args.reply_at is not None):
        parser.error("--recorded-reply и --reply-at используются с --video")
    if args.empty_at is not None and args.empty_video is None:
        parser.error("--empty-at используется с --empty-video")
    if args.reply_at is not None and (not math.isfinite(args.reply_at) or args.reply_at < 0):
        parser.error("--reply-at должен быть неотрицательным конечным временем")
    if args.arm == "scara" and args.video is not None:
        parser.error("Реальная рука используется только с живой камерой")
    if args.arm == "scara" and not args.confirm_reference:
        parser.error("Установите руку в исходную позу прошивки и передайте --confirm-reference")
    try:
        game = ChessGame(args.fen)
        if not game.board.is_valid():
            raise ValueError("Некорректная шахматная позиция")
        if not 0 <= args.min_confidence <= 1:
            raise ValueError("min-confidence должен быть от 0 до 1")
        options = {}
        if args.vision_config is not None:
            with args.vision_config.open("rb") as file:
                options = tomllib.load(file)["vision"]
        if args.experimental_vision:
            options.setdefault("align_frames", True)
            options.setdefault("transition_threshold", 10.0)
            options.setdefault("replacement_threshold", 25.0)
            options["calibrate_occupancy_from"] = frozenset(
                chess.square_name(square) for square in game.board.piece_map()
            )
        with ExitStack() as stack:
            if args.arm == "mock":
                arm = MockArm(game.board)
                slots = tuple(f"capture-{i}" for i in range(1, 33))
            else:
                config = ScaraConfig.from_file(args.scara_config, for_hardware=args.arm == "scara")
                if args.arm == "scara":
                    transport = SerialTransport.open(config)
                else:
                    transport = SerialTransport(EmulatedSerial(config), timeout=config.timeout)
                stack.callback(transport.close)
                arm = ScaraArm(game.board, config, transport)
                stack.callback(arm.close)
                arm.initialize(reference_confirmed=True)
                slots = tuple(config.slots)

            def prepare_real_move(plan):
                arm.sync_position(game.board)
                arm.validate_actions(plan.actions)
                print(f"Рука выполняет ответ: {plan.move.uci()}")

            if args.video is None:
                engine = stack.enter_context(StockfishEngine(EngineConfig.from_file(args.engine_config)))
                source = stack.enter_context(LiveCameraFrames(args.camera))
                video = None
                manual = ManualRobotTurn(game, arm)
                after_robot_move = None
            else:
                engine = RecordedReply(args.recorded_reply)
                video = stack.enter_context(VideoSource(args.video))
                source = video
                if args.reply_at is None:
                    manual = ManualRobotTurn(game, arm, output=lambda _: None)
                    after_robot_move = None
                elif args.experimental_vision:
                    manual = RecordedRobotTurn(
                        game, arm, video, args.reply_at, prompt=lambda _: "", output=lambda _: None
                    )
                    after_robot_move = manual.after
                else:
                    manual = RecordedRobotTurn(game, arm, video, args.reply_at)
                    after_robot_move = manual.after
                print(f"Прогон записи: ответ {engine.move.uci()} задан заранее.")
            vision = vision_from_inputs(source, args, options)
            stack.callback(vision.close)
            def detect_recorded_move(board, _before, observation):
                return detect_move_from_comparison(
                    board, observation, vision.comparison_scores(observation),
                    transition_threshold=options["transition_threshold"],
                    replacement_threshold=options["replacement_threshold"],
                )

            controller = GameController(
                game, vision, engine, arm,
                robot_color=args.robot_color == "white",
                capture_slots=slots,
                reserve=config.reserve_pieces() if args.arm != "mock" else None,
                min_confidence=args.min_confidence,
                observation_timeout=args.observation_timeout,
                wait_for_expected_position=video is None or args.experimental_vision,
                wait_for_robot_position=False if args.arm == "scara" else None,
                before_robot_move=prepare_real_move if args.arm == "scara" else manual.before,
                after_robot_move=after_robot_move,
                human_move_detector=detect_recorded_move if args.experimental_vision else None,
            )
            print(f"Порог confidence: {args.min_confidence}; ожидание: {args.observation_timeout} с")
            if args.experimental_vision:
                return run_experimental_replay(controller, video)
            return run_session(controller, video=video)
    except (KeyboardInterrupt, EOFError):
        print("\nДемонстрация остановлена.")
        return 0
    except (OSError, ValueError, TypeError, KeyError, cv2.error) as error:
        print(f"Ошибка запуска: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
