"""Exercise a single legal move using the USB driver or an in-memory Arduino."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import chess

from src.robot.move_planner import plan_move
from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import SerialTransport


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/scara.example.toml"))
    parser.add_argument("--move", required=True, help="UCI, например e2e4")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--emulator", action="store_true")
    parser.add_argument("--confirm-reference", action="store_true")
    args = parser.parse_args(argv)
    if not args.emulator and not args.confirm_reference:
        parser.error("Для USB установите руку в исходную позу и передайте --confirm-reference")
    try:
        config = ScaraConfig.from_file(args.config, for_hardware=not args.emulator)
        board = chess.Board(args.fen)
        if not board.is_valid():
            raise ValueError("Некорректная позиция")
        move = chess.Move.from_uci(args.move)
        plan = plan_move(board, move, capture_slots=tuple(config.slots), reserve=config.reserve_pieces())
        with ExitStack() as stack:
            if args.emulator:
                transport = SerialTransport(EmulatedSerial(config), timeout=config.timeout)
            else:
                transport = SerialTransport.open(config)
            stack.callback(transport.close)
            arm = ScaraArm(board, config, transport)
            stack.callback(arm.close)
            arm.initialize(reference_confirmed=True)
            arm.validate_actions(plan.actions)
            for action in plan.actions:
                result = arm.execute(action)
                print(f"{action}: {result.status.value} {result.message}")
                if not result.success:
                    return 1
            expected = board.copy()
            expected.push(move)
            if arm.pieces != expected.piece_map():
                raise RuntimeError("Virtual piece state does not match the move")
            print("Все команды завершены. Итог на настоящей доске требует проверки камерой.")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nВыполнение прервано. Проверьте положение руки и фигур.")
        return 1
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
