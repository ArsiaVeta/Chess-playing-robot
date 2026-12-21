"""Интерактивная калибровка доски относительно SCARA по центрам клеток."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import chess

from src.robot.scara_arm import ScaraArm
from src.robot.scara_config import BoardCalibration, CALIBRATION_SQUARES, MAX_SPEED, MIN_SPEED, ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import SerialTransport


HELP = """x+, x-, y+, y-, z+, z- [мм]  Перемещение по одной оси, шаг по умолчанию 1 мм
step ММ                     Изменить шаг
mark <a1…h8>                Записать XYZ выбранной клетки
marks                       Показать записанные точки
map                         Показать XYZ всех 64 клеток
check                       Проверить геометрию траекторий
save [путь]                 Сохранить точки, карту и отчёт в новый JSON
help                        Показать команды
stop, quit                  Завершить сессию и отключить приводы
Ctrl+C                      Прервать сессию, в том числе во время движения"""


def describe_point(point):
    return f"X={point.x:.3f} Y={point.y:.3f} Z={point.z:.3f}"


def positive_mm(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Шаг должен быть положительным конечным числом")
    return number


def build_report(calibration, config):
    points = {
        chess.square_name(square): calibration.square(square).rounded()
        for square in chess.SQUARES
    }
    issues = []
    travel = {}
    pair_count = 0

    diagnostics = {name: {"branches": [], "issues": [], "blocked_transfers": []} for name in points}
    park = replace(config.reference, z=round(config.travel_z, 3))

    def check(start, end, label, cell=None, *, both=False):
        branches = []
        try:
            if not config.has_mechanical_limits:
                config.check_segment(start, end)
                return [-1, 1]
            errors = []
            for branch in (-1, 1):
                try:
                    config.check_joint_path(start, end, branch, 0.0 if start == park else None)
                    branches.append(branch)
                    if not both:
                        break
                except ValueError as error:
                    errors.append(f"B{branch}: {error}")
            if not branches:
                raise ValueError(". ".join(errors))
        except ValueError as error:
            issue = f"{label} — {error}"
            issues.append(issue)
            if cell:
                diagnostics[cell]["issues"].append(issue)
        return branches

    for cell, point in points.items():
        # Check the measured plane as well as the game driver's working heights.
        check(point, point, f"{cell}, высота указателя", cell)
        above = replace(point, z=config.travel_z).rounded()
        if not check(above, above, f"{cell}, высота переноса", cell):
            continue
        travel[cell] = above
        # The return along the same segment reverses the joint angles of
        # the outward leg, including any wrap around the negative X axis.
        diagnostics[cell]["branches"] = check(park, above, f"парковка ↔ {cell}", cell, both=True)
        grip, release = config.grip_z, config.release_z
        if calibration.local_z:
            offset = calibration.z_offset(chess.parse_square(cell))
            diagnostics[cell]["z_offset_mm"] = round(offset, 6)
            try:
                grip = config.corrected_z(grip, offset)
                release = config.corrected_z(release, offset)
                for symbol in config.piece_heights:
                    for z in config.piece_z(chess.Piece.from_symbol(symbol)):
                        config.corrected_z(z, offset)
            except ValueError as error:
                issue = f"{cell} — {error}"
                diagnostics[cell]["issues"].append(issue)
                issues.append(issue)
                continue
        check(above, replace(above, z=round(grip, 3)), f"{cell}, высота захвата", cell)
        check(above, replace(above, z=round(release, 3)), f"{cell}, высота отпускания", cell)

    for left, right in combinations(travel, 2):
        if not check(travel[left], travel[right], f"{left} ↔ {right}"):
            diagnostics[left]["blocked_transfers"].append(right)
            diagnostics[right]["blocked_transfers"].append(left)
        pair_count += 1

    ux, uy = calibration.h1.x - calibration.a1.x, calibration.h1.y - calibration.a1.y
    vx, vy = calibration.a8.x - calibration.a1.x, calibration.a8.y - calibration.a1.y

    deviations = {}
    for name, point in calibration.anchors.items():
        square = chess.parse_square(name)
        fitted = calibration.plane(chess.square_file(square), chess.square_rank(square))
        deviations[name] = math.hypot(point.x - fitted.x, point.y - fitted.y)
    return {
        **calibration.map_data(),
        "fit": {"deviation_xy_mm": deviations,
                "rms_xy_mm": math.sqrt(sum(d*d for d in deviations.values()) / len(deviations)),
                "worst": max(deviations, key=deviations.get)},
        "link_lengths_mm": [config.link1, config.link2],
        "cells": {cell: asdict(point) for cell, point in points.items()},
        "diagnostics": diagnostics,
        "grid": {
            "file_step_mm": math.hypot(ux, uy) / 7,
            "rank_step_mm": math.hypot(vx, vy) / 7,
            "angle_degrees": math.degrees(math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy)),
        },
        "checks": {
            "reachable_cells": len(travel),
            "checked_pairs": pair_count,
            "issues": issues,
        },
    }


def save_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        # Publish the completed file without replacing an earlier calibration.
        os.link(temporary, path)
    finally:
        temporary.unlink()


def print_checks(report, output, *, issue_limit=8):
    checks = report["checks"]
    grid = report["grid"]
    fit = report["fit"]
    deviations = fit["deviation_xy_mm"]
    worst = fit["worst"]
    if len(deviations) > 3:
        output(f"Замеров {len(deviations)}. Отклонения от общей сетки XY до поправок, мм. "
               f"Среднеквадратичное {fit['rms_xy_mm']:.2f}, максимум {worst} {deviations[worst]:.2f}.")
        output("  ".join(f"{cell} {mm:.2f}" for cell, mm in sorted(deviations.items(), key=lambda p: -p[1])))
    else:
        output("Три замера задают сетку. Для оценки отклонений добавьте ещё клетки.")
    output(f"Шаг клетки: {grid['file_step_mm']:.2f} × {grid['rank_step_mm']:.2f} мм, "
           f"угол между осями: {grid['angle_degrees']:.2f}°.")
    output(f"Достижимо на высоте переноса: {checks['reachable_cells']}/64 клеток. "
           f"Проверено прямых переносов: {checks['checked_pairs']}/2016.")
    if checks["issues"]:
        output(f"Геометрических проблем: {len(checks['issues'])}.")
        for issue in checks["issues"][:issue_limit]:
            output(f"  {issue}")
        if issue_limit is not None and len(checks["issues"]) > issue_limit:
            output("Остальные проблемы можно посмотреть в сохранённом JSON.")
    else:
        output("Все перечисленные траектории проходят геометрическую проверку.")


def run_calibration(arm, output_path, *, speed=5.0, read=input, output=print):
    anchors = {}
    step = 1.0
    output(HELP)
    while True:
        try:
            line = read(f"{describe_point(arm.position)} мм | шаг {step:g} мм > ").strip()
        except EOFError:
            return
        if not line:
            continue
        words = line.split(maxsplit=1)
        command = words[0].lower()
        argument = words[1] if len(words) == 2 else ""
        try:
            if command in ("stop", "quit") and not argument:
                return
            if command == "help":
                output(HELP)
            elif command == "step":
                step = positive_mm(argument)
            elif len(command) == 2 and command[0] in "xyz" and command[1] in "+-":
                axis, direction = command
                distance = positive_mm(argument) if argument else step
                if direction == "-":
                    distance = -distance
                target = replace(arm.position, **{axis: getattr(arm.position, axis) + distance})
                arm.jog(target, speed=speed)
            elif command == "mark":
                cell = argument.lower()
                if cell not in chess.SQUARE_NAMES:
                    raise ValueError("Укажите клетку от a1 до h8")
                anchors[cell] = arm.position
                output(f"{cell} записана: {describe_point(arm.position)} мм")
            elif command == "marks":
                for cell in dict.fromkeys((*CALIBRATION_SQUARES, *anchors)):
                    output(f"{cell}  {describe_point(anchors[cell]) if cell in anchors else 'ожидает замера'}")
            elif command in ("map", "check", "save"):
                report = build_report(BoardCalibration.fit(anchors), arm.config)
                if command == "map":
                    output("Координаты центров и высота указателя, мм")
                    for cell, point in report["cells"].items():
                        output(f"{cell}  X={point['x']:.3f} Y={point['y']:.3f} Z={point['z']:.3f}")
                else:
                    print_checks(report, output)
                if command == "save":
                    path = Path(argument).expanduser() if argument else output_path
                    report["source"] = "emulator" if isinstance(arm.transport.connection, EmulatedSerial) else "usb"
                    try:
                        save_report(report, path)
                    except FileExistsError:
                        output(f"Файл уже есть: {path}. Выберите новый путь командой save.")
                    except OSError as error:
                        output(f"Ошибка записи: {error}")
                    else:
                        output(f"Сохранено: {path}")
            else:
                output("Неизвестная команда. Список команд — help.")
        except ValueError as error:
            if arm.faulted:
                raise
            output(f"Ошибка: {error}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--usb", action="store_true", help="Подключить реальную Arduino")
    mode.add_argument("--emulator", action="store_true", help="Эмулятор, режим по умолчанию")
    parser.add_argument("--config", type=Path, help="TOML с параметрами SCARA")
    parser.add_argument("--output", type=Path, help="Путь для команды save без аргумента")
    parser.add_argument("--speed", type=float, default=5.0, help="Скорость ручного подвода в мм/с")
    args = parser.parse_args(argv)
    if not MIN_SPEED <= args.speed <= MAX_SPEED:
        parser.error("--speed должна быть от 5 до 250 мм/с")

    config_path = args.config or Path("config/scara.local.toml" if args.usb else "config/scara.example.toml")
    output_path = args.output or Path("data/scara-board.json" if args.usb else "data/scara-board.emulator.json")
    try:
        config = ScaraConfig.from_file(config_path, load_calibration=False)
        with ExitStack() as stack:
            if args.usb:
                print("Уберите фигуры, поддержите Z и закройте Serial Monitor.")
                print(f"Порт {config.port}. Пределы ручного Z: {config.lower_z:g}…{config.upper_z:g} мм.")
                if input("Рабочая зона свободна и пределы Z проверены? Введите yes > ").strip().lower() != "yes":
                    return 0
                transport = SerialTransport.open(config)
            else:
                print("Эмулятор SCARA.")
                transport = SerialTransport(EmulatedSerial(config), timeout=config.timeout)
            arm = ScaraArm(chess.Board(None), config, transport)
            stack.callback(arm.close)
            if args.usb:
                transport.command("M18")
                print(f"Выставьте руку вручную в референс прошивки ({describe_point(config.reference)} мм).")
                if input("Референс выставлен? Введите yes > ").strip().lower() != "yes":
                    return 0
            arm.initialize(reference_confirmed=True)
            print("На экране последняя XYZ, подтверждённая Arduino. Геометрическая проверка "
                  "оценивает рабочую область. Столкновения и точность проверяются на стенде.")
            run_calibration(arm, output_path, speed=args.speed)
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\nКалибровка прервана. Перед новой сессией проверьте референс.")
        return 130
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(main())
    from src.robot.scara_calibration_app import main as launch_app

    sys.exit(launch_app())
