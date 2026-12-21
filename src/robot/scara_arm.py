"""Translate logical piece operations into the project's USB G-code protocol."""

from copy import copy
from dataclasses import dataclass, replace
from math import cos, degrees, pi, sin, tau

import chess

from src.robot.arm import ActionResult, ActionStatus, Arm, MovePiece, RemovePiece, PlaceReservePiece
from src.robot.scara_config import DEFAULT_LINK_LENGTHS, MAX_SPEED, MIN_SPEED, Point, finite_number
from src.robot.scara_geometry import check_elbow_scan, check_shoulder_scan, joint_angles
from src.robot.serial_transport import ProtocolError, valid_edges


@dataclass(frozen=True)
class ArmCommand:
    wire: str
    position: Point | None = None
    branch: int | None = None
    shoulder: float | None = None
    stage: str = ""


# M675 energized repeat modes. The approach height for T3 is Z-1, otherwise Z0.
_REPEAT_MODES = {"ZXY": (3, 60), "XY": (4, 55), "Y": (5, 25)}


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
        self._reset_trim()
        self.reference_axes = ""  # Manual until a successful optical initialization.
        self._repeat_edges = (None, None)
        self.home_edges = (None, None)  # shoulder, elbow. None uses the flag midpoint.

    def _prepare_reference(self):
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
        if getattr(self.transport, "positive_z", False):
            if not self.config.z_positive_up or self.config.upper_z != 0 or self.config.lower_z >= 0:
                raise ValueError("Настройте Z+ вверх, верх 0 и отрицательный нижний предел")
            self.transport.command(f"M674 Z{self.config.lower_z:.3f}")
        elif getattr(self.transport, "supports_checked_commands", False) and getattr(
                self.transport, "supports_endstops", False) and self.config.z_positive_up:
            raise ValueError("Обновите прошивку для Z+ вверх")

    def _reset_trim(self):
        self.trim_origin = None
        self.motor_steps = dict.fromkeys("XYZ", 0)

    def trim_motor(self, axis, count):
        """One checked STEP burst. Offsets are relative to the last normal motion."""
        if axis not in self.motor_steps or type(count) is not int or not 1 <= abs(count) <= 16:
            raise ValueError("Выберите мотор X, Y или Z и от 1 до 16 микрошагов")
        if self.faulted or self.transport.faulted or self.transport.closed:
            raise RuntimeError("Подключите руку заново")
        if not getattr(self.transport, "motor_trim", False):
            raise ValueError("Обновите прошивку Mega для микрошагов")
        offsets = self.motor_steps.copy()
        offsets[axis] += count
        limit = 3200 if self.ready else 64
        if abs(offsets[axis]) > limit:
            raise ValueError(f"Достигнут предел подстройки ±{limit} микрошагов")
        origin = self.trim_origin or (self.position, self.shoulder, self.branch)
        if self.ready:
            target, shoulder, branch = self._trim_pose(origin, offsets)
            self.verify_position()
        else:
            check_shoulder_scan(self.config, 4)
            check_elbow_scan(self.config)
            if axis == "Z" and count > 0:
                if count != 1:
                    raise ValueError("До референса Z+ доступен только по одному микрошагу")
                if self.transport.command("M119")["Z"]:
                    raise ValueError("Верхний датчик Z уже перекрыт")
        try:
            if not self.ready and self.trim_origin is None:
                self._prepare_reference()
            self.transport.command(f"M676 T{int(self.ready)} {axis}{count}")
            self.trim_origin, self.motor_steps = origin, offsets
            if self.ready:
                self.position, self.shoulder, self.branch = target, shoulder, branch
                self.verify_position()
            return self.transport.command("M119")
        except BaseException:
            self._stop()
            raise

    def _trim_pose(self, origin, offsets):
        point, start, branch = origin
        cfg = self.config
        _, elbow = joint_angles(point.x, point.y, cfg.link1, cfg.link2, branch)
        dy = offsets["Y"] * tau / 14400
        # The elbow belt is driven relative to the shoulder. A raw Y pulse
        # turns both joints even though the X driver receives no pulses.
        elbow += offsets["X"] * tau * 16 * 33 / (3200 * 62**2) - dy * 33 / 62
        shoulder = start + dy
        if abs(elbow) >= pi:
            raise ValueError("Достигнут предел локтя")
        if abs(elbow) < 1e-6:
            elbow = 0.0
        branch = self.branch if not elbow else (1 if elbow > 0 else -1)
        if branch != self.branch and not self._can_switch(self.position, self.shoulder):
            raise ValueError("Для смены ветви локтя нужен вытянутый референс")
        target = Point(cfg.link1*cos(shoulder) + cfg.link2*cos(shoulder + elbow),
                       cfg.link1*sin(shoulder) + cfg.link2*sin(shoulder + elbow),
                       round(point.z + offsets["Z"] / 400, 6))
        if not offsets["X"] and not offsets["Y"]:
            target = replace(point, z=target.z)
        cfg.check_joint_path(self.position, target, branch, self.shoulder)
        return target, shoulder, branch

    def initialize(self, *, reference_confirmed=False, shoulder_scan=False, edges=None, center=False, pair=False, with_z=False, teach_pair=False):
        """Manual by default. Optical scans require explicit confirmation."""
        if self.ready or self.faulted:
            raise RuntimeError("Restore the physical reference and create a new arm session")
        if not reference_confirmed:
            raise ValueError("Confirm physical placement at the configured reference")
        if teach_pair and (not pair or with_z):
            raise ValueError("Обучение X/Y требует ручной установки Z")
        if with_z and not pair or pair and not center:
            raise ValueError("Выберите режим центрирования суставов")
        if pair:
            check_elbow_scan(self.config)
            if self.config.timeout < (60 if with_z else 55):
                raise ValueError(f"Для поиска нужен тайм-аут USB не менее {60 if with_z else 55} секунд")
        if center and (not shoulder_scan or edges is not None):
            raise ValueError("Поиск центра выполняется без сохранённых поправок")
        if edges is not None and (not shoulder_scan or not valid_edges(edges)):
            raise ValueError("Проверьте калибровку плеча")
        measured = None
        if shoulder_scan:
            check_shoulder_scan(self.config, 18 if center else 16 if edges else 14)
            if self.config.timeout < 25:
                raise ValueError("Для поиска плеча нужен тайм-аут USB не менее 25 секунд")
        try:
            if self.trim_origin is None:
                self._prepare_reference()
            else:
                # The drivers are holding the user's fine adjustment. Never
                # send M18 between that adjustment and capturing the zero.
                self.transport.command(f"M674 Z{self.config.lower_z:.3f}")
            if pair:
                if not getattr(self.transport, "full_home" if with_z else "pair_home", False):
                    raise ValueError("Обновите прошивку для поиска суставов")
                levels = self.transport.command("M119")
                if not levels["X"] or not levels["Y"] or (with_z and levels["Z"]):
                    raise ValueError("Перекройте X− и Y− флажками. Для поиска Z освободите Z−.")
                if teach_pair or any(self.home_edges):
                    if not getattr(self.transport, "supports_rehome", False):
                        raise ValueError("Обновите прошивку для обучения X/Y")
                    wire = self._home_wire(1 if teach_pair else 2 if with_z else 0)
                else:
                    wire = "M673" if with_z else "M672"
                measured = self.transport.command(wire)
                levels = self.transport.command("M119")
                if not all(levels[k] for k in ("XYZ" if with_z else "XY")):
                    raise ProtocolError("Потерян оптический референс")
            elif shoulder_scan:
                capability = "supports_shoulder_center" if center else "supports_shoulder_home"
                if not getattr(self.transport, capability, False):
                    raise ValueError("Обновите прошивку для поиска плеча")
                if self.transport.command("M119")["Y"] != 1:
                    raise ValueError("Перед поиском флажок должен перекрыть Y−")
                left, right = edges or (0, 0)
                measured = self.transport.command("M671" if center else f"M670 X{left} Y{right}")
                if not valid_edges(measured) or (edges and abs(sum(measured) - sum(edges)) > 4):
                    raise ProtocolError("Проверьте ширину флажка плеча")
                if self.transport.command("M119")["Y"] != 1:
                    raise ProtocolError("После поиска потерян сигнал плеча")
            else:
                self.transport.command("G92")
                self.transport.command("M17")
            self.position = self.config.reference
            self.branch = -1
            self.shoulder = 0.0
            self._reset_trim()
            self.ready = True
            self._verify_if_supported()
            if teach_pair:
                self.home_edges = measured
            if pair:
                self.reference_axes = "ZXY" if with_z else "XY"
                self._repeat_edges = self.home_edges
            elif shoulder_scan:
                self.reference_axes = "Y"
                self._repeat_edges = (None if center else (edges or measured), None)
            return measured
        except BaseException:
            self._stop()
            raise

    def _home_wire(self, mode):
        shoulder, elbow = self._repeat_edges if mode >= 3 else self.home_edges
        if mode == 1:
            shoulder, elbow = None, None
        xm, xp = elbow or (0, 0)
        ym, yp = shoulder or (0, 0)
        return f"M675 T{mode} X{xm} Y{xp} Z{ym} E{yp}"

    def _repeat_axes(self, after_move):
        return self.reference_axes.removeprefix("Z") if after_move else self.reference_axes

    def repeat_label(self, *, after_move=False):
        axes = self._repeat_axes(after_move)
        if axes == "Y":
            return "Плечо · обученный ноль" if self._repeat_edges[0] else "Плечо · центр флажка"
        return {"": "Возврат без поиска", "XY": "Поиск X → Y", "ZXY": "Поиск Z → X → Y"}[axes]

    def _rehome_command(self, *, after_move=False):
        axes = self._repeat_axes(after_move)
        if not axes:
            return None
        mode, minimum = _REPEAT_MODES[axes]
        if mode == 3:
            if not (self.transport.supports_rehome and self.transport.full_home) or self.config.lower_z > -2:
                raise ValueError("Для поиска Z нужны обновлённая Mega и ход Z от 2 мм")
        elif not getattr(self.transport, "repeat_joints", False):
            raise ValueError("Для повторного поиска без Z обновите прошивку Mega")
        if self.config.timeout < minimum:
            raise ValueError(f"Для поиска нужен тайм-аут от {minimum} с")
        if "X" in axes:
            check_elbow_scan(self.config)
        check_shoulder_scan(self.config, 16 if axes == "Y" and self._repeat_edges[0] else 18)
        return ArmCommand(self._home_wire(mode), self.config.reference, -1, 0.0,
                          self.repeat_label(after_move=after_move))

    def rehome(self, *, speed=None):
        scan = self._rehome_command()
        approach = self.config.reference
        if "Z" in self.reference_axes:
            approach = replace(approach, z=-1.0)
        commands = self.plan_move_to(approach, speed=speed)
        if abs(commands[-1].shoulder if commands else self.shoulder) > 1e-5:
            raise ValueError("Для поиска нужно выпрямить руку в нулевой ветви плеча")
        self._verify_if_supported()
        return self._send_jog([*commands, scan] if scan else commands)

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
        """Accept piece identities after a recognized or manually entered human turn."""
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
            if command.wire.startswith("M675 "):
                self.verify_position()
                axes = {"T3": "ZXY", "T4": "XY", "T5": "Y"}[command.wire.split()[1]]
                levels = self.transport.command("M119")
                if any(levels[k] != int(k != "Z") for k in axes):
                    raise ProtocolError(f"Проверьте флажки перед поиском {axes}")
                self.transport.command(command.wire)
                levels = self.transport.command("M119")
                if not all(levels[k] for k in axes):
                    raise ProtocolError("Потерян оптический референс после поиска")
            else:
                self.transport.command(command.wire)
            if command.position is not None:
                self._reset_trim()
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
        return self._send_jog(self.plan_jog(target, speed=speed, branch=branch))

    def plan_jog(self, target, *, speed=None, branch=None):
        """Check a single straight segment without an intermediate waypoint."""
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
            return []
        self._require_branch_support((command,))
        return [command]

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

    def move_above(self, target, *, speed=None, keep_z=False):
        return self._send_jog(self.plan_move_above(target, speed=speed, keep_z=keep_z))

    def plan_move_above(self, target, *, speed=None, keep_z=False):
        """Preview a cell approach. Only manual teaching opts into a fixed current Z."""
        if not keep_z:
            return self.plan_move_to(self._over(target), speed=speed)
        speed = self.config.speed if speed is None else speed
        self._check_jog(speed)
        destination = replace(target, z=self.position.z).rounded()
        commands = self._route_above(self.position, destination, speed, self.branch, self.shoulder)
        self._require_branch_support(commands)
        return commands

    def move_to(self, target, *, speed=None, target_branch=None):
        """Validate a clearance-height approach and descent before sending any leg."""
        return self._send_jog(self.plan_move_to(target, speed=speed, target_branch=target_branch))

    def plan_move_to(self, target, *, speed=None, target_branch=None):
        """Return the same checked route for display without writing to USB."""
        speed = self.config.speed if speed is None else speed
        self._check_jog(speed)
        target = target.rounded()
        if target_branch in (None, self.branch) and (target.x, target.y) == (self.position.x, self.position.y):
            if target == self.position:
                return []
            return self._plan_route([((self.position, target, self.branch),)], speed, self.branch, self.shoulder)
        raised, destination = self._over(self.position), self._over(target)
        commands = []
        shoulder = self.shoulder
        if raised != self.position:
            commands.extend(self._plan_route([((self.position, raised, self.branch),)], speed, self.branch, shoulder))
            shoulder = commands[-1].shoulder
        commands.extend(self._route_above(raised, destination, speed, self.branch, shoulder, target_branch=target_branch))
        if destination != target:
            branch, shoulder = commands[-1].branch, commands[-1].shoulder
            commands.extend(self._plan_route([((destination, target, branch),)], speed, branch, shoulder))
        self._require_branch_support(commands)
        return commands

    def _route_above(self, raised, destination, speed, branch, shoulder, *, choose_branch=True, target_branch=None):
        if target_branch is not None:
            if target_branch not in (-1, 1):
                raise ValueError("Неверная ветвь точки ожидания")
            if target_branch != branch:
                park = replace(self.config.reference, z=raised.z).rounded()
                approach = () if raised == park else ((raised, park, branch),)
                return self._plan_route([(*approach, (park, destination, target_branch))], speed, branch, shoulder)
            choose_branch = False
        if raised == destination:
            return []

        park = replace(self.config.reference, z=raised.z).rounded()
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
        actions = tuple(actions)
        for index, action in enumerate(actions, start=1):
            commands = trial._commands(*trial._resolve(action), final=index == len(actions))
            plan.extend(commands)
            last_move = next(command for command in reversed(commands) if command.position is not None)
            trial.branch = last_move.branch
            trial.shoulder = last_move.shoulder
            trial._commit(action)
            trial.position = last_move.position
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
        return self.execute_step(action, final=True)

    def execute_step(self, action, *, final):
        if not self.ready or self.faulted or self.transport.faulted or self.transport.closed:
            result = ActionResult(ActionStatus.EMERGENCY_STOP, "Arm uninitialized or requires recovery")
        else:
            try:
                source, target = self._resolve(action)
                commands = self._commands(source, target, final=final)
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
        lift = config.z_height(config.travel_z - grip_z)
        if heights and config.board_calibration and config.board_calibration.local_z:
            # At fixed transfer Z, clearance is smallest over the highest part of the board.
            lift -= max(config.z_height(config.board_calibration.z_offset(sq)) for sq in chess.SQUARES)
        if heights and lift < max(heights) + config.clearance:
            raise ValueError("Недостаточно подъёма над фигурами на выбранной высоте переноса")
        return grip_z, release_z

    def _commands(self, source, target, *, final=True):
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

        def travel(point, stage, target_branch=None):
            nonlocal current, branch, shoulder
            choose_branch = getattr(self.transport, "supports_scara_branch", False) or config.board_calibration is not None
            for command in self._route_above(current, point, config.speed, branch, shoulder, choose_branch=choose_branch,
                                             target_branch=target_branch):
                current = command.position
                branch = command.branch
                shoulder = command.shoulder
                commands.append(replace(command, stage=stage if current == point else "Через референс"))

        if self._over(current) != current:
            move(self._over(current), "Переход на высоту переноса")
        over_source, over_target = map(self._over, (source, target))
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
        custom = config.wait_xyz is not None
        if final and config.rehome_after_move:
            scan = self._rehome_command(after_move=True)
            travel(self._over(config.reference), "Подход к референсу")
            if abs(shoulder) > 1e-5:
                raise ValueError("Проверьте ветвь плеча перед поиском")
            if current != config.reference:
                move(config.reference, "Возврат на известную высоту Z")
            if scan:
                commands.append(scan)
        elif final or not custom:
            wait = Point(*config.wait_xyz).rounded() if custom else config.reference
            travel(self._over(wait), "К точке ожидания" if custom else "Возврат к референсу", config.wait_branch)
            if current != wait:
                move(wait, "Z ожидания" if custom else "Z референса")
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
