"""Translate logical piece operations into the project's USB G-code protocol."""

from copy import copy
from dataclasses import dataclass, replace
from math import degrees

import chess

from src.robot.arm import ActionResult, ActionStatus, Arm, MovePiece, RemovePiece, PlaceReservePiece
from src.robot.scara_config import DEFAULT_LINK_LENGTHS, MAX_SPEED, MIN_SPEED, Point, finite_number
from src.robot.scara_geometry import joint_angles
from src.robot.serial_transport import ProtocolError


@dataclass(frozen=True)
class ArmCommand:
    wire: str
    position: Point | None = None
    branch: int | None = None
    shoulder: float | None = None
    stage: str = ""


class ScaraArm(Arm):
    def __init__(self, board, config, transport, *, reserve=None):
        self.config = config
        self.transport = transport
        self.pieces = dict(board.piece_map())
        self.reserve = config.reserve_pieces() if reserve is None else dict(reserve)
        self.captured = {}
        self.position = config.reference
        self.branch = -1
        self.shoulder = 0.0
        self.ready = False
        self.faulted = False
        self.log = []

    def initialize(self, *, reference_confirmed=False):
        """G92 establishes the manually positioned reference without moving axes."""
        if self.ready or self.faulted:
            raise RuntimeError("Restore the physical reference and create a new arm session")
        if not reference_confirmed:
            raise ValueError("Confirm physical placement at the configured reference")
        try:
            self.transport.probe()
            self.transport.command("M18")
            self._configure_geometry()
            if getattr(self.transport, "supports_joint_limits", False):
                limits = [
                    f"{word}{angle:.9g}"
                    for words, bounds in (("XY", self.config.shoulder_limits), ("ZE", self.config.elbow_limits))
                    if bounds is not None
                    for word, angle in zip(words, bounds)
                ]
                self.transport.command(" ".join(("M665", *limits)))
            elif self.config.shoulder_limits or self.config.elbow_limits:
                raise ValueError("Для настройки пределов суставов обновите прошивку SCARA.")
            self.transport.command("G92")
            self.transport.command("M17")
            self.position = self.config.reference
            self.branch = -1
            self.shoulder = 0.0
            self.ready = True
            self._verify_if_supported()
        except BaseException:
            self._stop()
            raise

    def _verify_if_supported(self):
        if getattr(self.transport, "supports_checked_commands", False):
            self.verify_position()

    def verify_position(self):
        """Check the controller's calculated pose. M114 is not encoder feedback."""
        if not self.transport.supports_scara_branch:
            raise ValueError("Команда M114 доступна после обновления прошивки.")
        try:
            report = self.transport.command("M114")
            if not self.ready:
                return report
            if report is None:
                raise ProtocolError("Arduino потеряла референс")
            point = self.position
            _, elbow = joint_angles(point.x, point.y, self.config.link1, self.config.link2, self.branch)
            # M114 prints mm to 3 decimals and angles to 2. AVR float32 loses
            # some angular precision near the fully extended reference.
            if (report.branch != self.branch
                    or max(abs(point.x - report.x), abs(point.y - report.y), abs(point.z - report.z)) > 0.0011
                    or abs(degrees(self.shoulder) - report.shoulder_deg) > 0.15
                    or abs(degrees(elbow) - report.elbow_deg) > 0.15):
                raise ProtocolError(
                    f"Позиции расходятся. Arduino X{report.x:g} Y{report.y:g} Z{report.z:g} B{report.branch} "
                    f"({report.shoulder_deg:g}°, {report.elbow_deg:g}°), "
                    f"ожидалось X{point.x:g} Y{point.y:g} Z{point.z:g} B{self.branch} "
                    f"({degrees(self.shoulder):.2f}°, {degrees(elbow):.2f}°)"
                )
            return report
        except BaseException:
            self._stop()
            raise

    def _configure_geometry(self):
        desired = (self.config.link1, self.config.link2)
        actual = self.transport.link_lengths
        if actual == desired:
            return
        if not self.transport.supports_geometry_config:
            if actual is None and desired == DEFAULT_LINK_LENGTHS:
                return
            reported = "" if actual is None else f" Сейчас Arduino сообщает {actual[0]:g} и {actual[1]:g} мм."
            raise ValueError(
                f"Обновите прошивку Arduino, чтобы применить длины {desired[0]:g} и {desired[1]:g} мм.{reported}"
            )
        self.transport.command(f"M669 X{desired[0]:.3f} Y{desired[1]:.3f}")
        self.transport.probe()
        if self.transport.link_lengths != desired:
            raise ValueError("Arduino не подтвердила заданные длины звеньев")

    def sync_position(self, board):
        """Accept piece identities after a camera-confirmed human turn."""
        if self.faulted or self.transport.faulted or self.transport.closed:
            raise RuntimeError("Arm needs recovery")
        self.pieces = dict(board.piece_map())

    def _check_jog(self, speed):
        if not self.ready or self.faulted or self.transport.faulted or self.transport.closed:
            raise RuntimeError("Arm uninitialized or requires recovery")
        if not finite_number(speed) or not MIN_SPEED <= speed <= MAX_SPEED:
            raise ValueError("Скорость должна быть от 5 до 250 мм/с")

    def _send(self, commands, *, on_command=None, verify_start=True):
        if not commands:
            return
        if verify_start:
            self._verify_if_supported()
        for command in commands:
            self.transport.command(command.wire)
            if command.position is not None:
                self.position = command.position
                self.branch = command.branch
                self.shoulder = command.shoulder
            if on_command is not None:
                on_command(command)
        self._verify_if_supported()

    def _send_jog(self, commands):
        self._require_branch_support(commands)
        try:
            self._send(commands, verify_start=False)
        except BaseException:
            self._stop()
            raise
        return self.position

    def jog(self, target, *, speed=None, branch=None):
        """Move the tool in Cartesian coordinates and return the confirmed target."""
        speed = self.config.speed if speed is None else speed
        self._check_jog(speed)
        target = target.rounded()
        can_switch = self._can_switch(self.position, self.shoulder)
        if branch is not None:
            if type(branch) is not int or branch not in (-1, 1):
                raise ValueError("Ветвь локтя должна быть B-1 или B1")
            branches = (branch,)
        elif can_switch and (
            getattr(self.transport, "supports_scara_branch", False) or self.config.board_calibration is not None
        ):
            branches = (self.branch, -self.branch)
        else:
            branches = (self.branch,)
        options = [((self.position, target, candidate),) for candidate in branches]
        command, = self._plan_route(options, speed, self.branch, self.shoulder)
        if command.position == self.position and command.branch == self.branch:
            return self.position
        return self._send_jog((command,))

    def _over(self, point):
        return Point(point.x, point.y, self.config.travel_z).rounded()

    def _can_switch(self, point, shoulder):
        reference = self.config.reference
        return point.x == reference.x and point.y == reference.y and abs(shoulder) < 1e-5

    def _plan_route(self, options, speed, branch, shoulder):
        best = None
        error = None
        for legs in options:
            peak, angle, active = 0.0, shoulder, branch
            commands = []
            try:
                for start, end, desired in legs:
                    if active != desired and not self._can_switch(start, angle):
                        raise ValueError("Для смены ветви локтя нужен вытянутый референс.")
                    excursion, angle = self.config.check_joint_path(start, end, desired, angle)
                    peak = max(peak, excursion)
                    commands.append(self._move_command(end, speed, desired, angle, switch=active != desired))
                    active = desired
            except ValueError as rejected:
                error = error or rejected
                continue
            if best is None or peak + 1e-7 < best[0]:
                best = (peak, commands)
        if best is None:
            raise error
        return best[1]

    def _require_branch_support(self, commands):
        if not getattr(self.transport, "supports_scara_branch", False) and any(
            command.position is not None and command.branch != self.branch for command in commands
        ):
            raise ValueError("Для этой траектории нужна вторая ветвь локтя. Обновите прошивку SCARA.")

    def move_above(self, target, *, speed=None):
        """Approach a cell at transfer height, passing through reference to switch elbows."""
        return self.move_to(self._over(target), speed=speed)

    def move_to(self, target, *, speed=None):
        """Validate a clearance-height approach and descent before sending any leg."""
        return self._send_jog(self.plan_move_to(target, speed=speed))

    def plan_move_to(self, target, *, speed=None):
        """Return the same checked route for display without writing to USB."""
        speed = self.config.speed if speed is None else speed
        self._check_jog(speed)
        target = target.rounded()
        if (target.x, target.y) == (self.position.x, self.position.y):
            if target == self.position:
                return []
            return self._plan_route([((self.position, target, self.branch),)], speed, self.branch, self.shoulder)
        raised, destination = self._over(self.position), self._over(target)
        commands = []
        shoulder = self.shoulder
        if raised != self.position:
            commands.extend(self._plan_route([((self.position, raised, self.branch),)], speed, self.branch, shoulder))
            shoulder = commands[-1].shoulder
        commands.extend(self._route_above(raised, destination, speed, self.branch, shoulder))
        if destination != target:
            branch, shoulder = commands[-1].branch, commands[-1].shoulder
            commands.extend(self._plan_route([((destination, target, branch),)], speed, branch, shoulder))
        self._require_branch_support(commands)
        return commands

    def _route_above(self, raised, destination, speed, branch, shoulder, *, choose_branch=True):
        if raised == destination:
            return []

        park = self._over(self.config.reference)
        options = [((raised, destination, branch),)]
        approach = () if raised == park else ((raised, park, branch),)
        if choose_branch:
            options.append((*approach, (park, destination, -branch)))
        try:
            return self._plan_route(options, speed, branch, shoulder)
        except ValueError as direct_error:
            if not approach or destination == park:
                raise
            try:
                return self._plan_route([(*approach, (park, destination, branch))], speed, branch, shoulder)
            except ValueError:
                raise direct_error from None

    @property
    def gripper_ready(self):
        return (not self.faulted and not self.transport.faulted and not self.transport.closed
                and self.transport.probed)

    def set_gripper(self, *, close, angle=None):
        if not self.gripper_ready:
            raise RuntimeError("Сначала подключите Arduino")
        command = self._gripper_command(close, angle)
        try:
            self.transport.command(command)
        except BaseException:
            self._stop()
            raise

    def _gripper_command(self, close, angle):
        command = "M3" if close else "M5"
        if angle is None:
            return command
        limits = getattr(self.transport, "servo_limits", None)
        if limits is None:
            raise ValueError("Прошивка не сообщила пределы SG90. Оставьте заводские углы или обновите прошивку проекта.")
        if type(angle) is not int or not min(limits) <= angle <= max(limits):
            raise ValueError(f"Рабочий диапазон SG90 по прошивке: {min(limits)}…{max(limits)}°")
        return f"{command} T{angle}"

    def validate_actions(self, actions):
        self._plan_actions(actions)

    def _plan_actions(self, actions):
        trial = copy(self)
        trial.pieces = self.pieces.copy()
        trial.captured = self.captured.copy()
        trial.reserve = self.reserve.copy()
        plan = []
        for action in actions:
            commands = trial._commands(*trial._resolve(action))
            plan.extend(commands)
            last_move = next(command for command in reversed(commands) if command.position is not None)
            trial.branch = last_move.branch
            trial.shoulder = last_move.shoulder
            trial._commit(action)
            trial.position = self.config.reference.rounded()
        return plan

    def plan_trial(self, board, actions, calibration, *, speed):
        """Check a standalone board layout from the arm's current position."""
        self._check_jog(speed)
        if calibration is None:
            raise ValueError("Откройте или рассчитайте карту руки")
        trial = copy(self)
        trial.config = replace(self.config, board_calibration=calibration, speed=speed)
        trial.pieces = board.piece_map()
        trial.captured = {}
        trial.reserve = self.config.reserve_pieces()
        return trial._plan_actions(actions)

    def execute_trial(self, board, actions, calibration, *, speed, on_command=None):
        """Run the entire checked route on this arm without modifying game pieces."""
        commands = self.plan_trial(board, actions, calibration, speed=speed)
        try:
            self._send(commands, on_command=on_command)
        except BaseException:
            self._stop()
            raise

    def execute(self, action):
        if not self.ready or self.faulted or self.transport.faulted or self.transport.closed:
            result = ActionResult(ActionStatus.EMERGENCY_STOP, "Arm uninitialized or requires recovery")
        else:
            try:
                source, target = self._resolve(action)
                commands = self._commands(source, target)
            except (ValueError, KeyError, TypeError) as error:
                result = ActionResult(ActionStatus.INVALID, str(error))
            else:
                try:
                    self._send(commands)
                    self._commit(action)
                    result = ActionResult(ActionStatus.SUCCESS)
                except TimeoutError as error:
                    self._stop()
                    result = ActionResult(ActionStatus.TIMEOUT, str(error))
                except OSError as error:
                    self._stop()
                    result = ActionResult(ActionStatus.COMMUNICATION_ERROR, str(error))
                except BaseException:
                    self._stop()
                    raise
        self.log.append((action, result))
        return result

    def _resolve(self, action):
        config = self.config
        if isinstance(action, MovePiece):
            if action.source not in self.pieces or action.target in self.pieces:
                raise ValueError("Empty source or occupied target")
            grip_z, release_z = self._checked_piece_z(self.pieces[action.source])
            return config.square(action.source, grip_z), config.square(action.target, release_z)
        if isinstance(action, RemovePiece):
            if action.square not in self.pieces or action.slot in self.captured or action.slot in self.reserve:
                raise ValueError("Invalid removal or occupied slot")
            grip_z, release_z = self._checked_piece_z(self.pieces[action.square])
            return config.square(action.square, grip_z), config.slot(action.slot, release_z)
        if isinstance(action, PlaceReservePiece):
            if self.reserve.get(action.slot) != action.piece or action.target in self.pieces:
                raise ValueError("Reserve unavailable or target occupied")
            grip_z, release_z = self._checked_piece_z(action.piece)
            return config.slot(action.slot, grip_z), config.square(action.target, release_z)
        raise ValueError("Unknown action")

    def _checked_piece_z(self, piece):
        config = self.config
        grip_z, release_z = config.piece_z(piece)
        heights = [
            profile.height for other in (*self.pieces.values(), *self.reserve.values(), *self.captured.values())
            if (profile := config.piece_heights.get(other.symbol().lower())) is not None
            and profile.height is not None
        ]
        if heights and config.z_height(config.travel_z - grip_z) < max(heights) + config.clearance:
            raise ValueError("Недостаточно подъёма над фигурами на выбранной высоте переноса")
        return grip_z, release_z

    def _commands(self, source, target):
        config = self.config
        if self._over(source) == self._over(target):
            raise ValueError("Точки захвата и отпускания совпадают после округления до 0,001 мм")
        commands = []
        current = self.position
        branch = self.branch
        shoulder = self.shoulder

        def move(point, stage):
            nonlocal current, shoulder
            command, = self._plan_route([((current, point.rounded(), branch),)], config.speed, branch, shoulder)
            current = command.position
            shoulder = command.shoulder
            commands.append(replace(command, stage=stage))

        def travel(point, stage):
            nonlocal current, branch, shoulder
            choose_branch = getattr(self.transport, "supports_scara_branch", False) or config.board_calibration is not None
            for command in self._route_above(current, point, config.speed, branch, shoulder, choose_branch=choose_branch):
                current = command.position
                branch = command.branch
                shoulder = command.shoulder
                commands.append(replace(command, stage=stage if current == point else "Через референс"))

        if self._over(current) != current:
            move(self._over(current), "Переход на высоту переноса")
        park, over_source, over_target = map(self._over, (config.reference, source, target))
        travel(over_source, "Подход к фигуре")
        open_gripper = self._gripper_command(False, config.open_angle)
        close_gripper = self._gripper_command(True, config.grip_angle)
        servo_limits = getattr(self.transport, "servo_limits", None)
        if servo_limits is not None and (config.open_angle is not None or config.grip_angle is not None):
            default_close, default_open = servo_limits
            actual_open = default_open if config.open_angle is None else config.open_angle
            actual_close = default_close if config.grip_angle is None else config.grip_angle
            if (actual_open - actual_close) * (default_open - default_close) <= 0:
                raise ValueError("Проверьте порядок и разницу углов открытия и закрытия захвата")
        commands.append(ArmCommand(open_gripper, stage="Открытие захвата"))
        move(source, "Спуск к фигуре")
        commands.append(ArmCommand(close_gripper, stage="Закрытие захвата"))
        move(over_source, "Подъём фигуры")
        travel(over_target, "Перенос фигуры")
        move(target, "Спуск к месту назначения")
        commands.append(ArmCommand(open_gripper, stage="Отпускание фигуры"))
        move(over_target, "Подъём захвата")
        travel(park, "Возврат к референсу")
        if config.travel_z != config.reference.z:
            move(config.reference, "Z референса")
        self._require_branch_support(commands)
        return commands

    def _move_command(self, target, speed, branch, shoulder, *, switch):
        wire = f"G1 X{target.x:.3f} Y{target.y:.3f} Z{target.z:.3f} F{speed:.3f}"
        if switch:
            wire += f" B{branch}"
        return ArmCommand(wire, target, branch, shoulder)

    def _commit(self, action):
        if isinstance(action, MovePiece):
            self.pieces[action.target] = self.pieces.pop(action.source)
        elif isinstance(action, RemovePiece):
            self.captured[action.slot] = self.pieces.pop(action.square)
        else:
            self.pieces[action.target] = self.reserve.pop(action.slot)

    def _stop(self):
        self.faulted = True
        self.transport.stop()

    def close(self):
        self._stop()
        self.transport.close()
