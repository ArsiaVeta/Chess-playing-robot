"""Translate logical piece operations into the project's USB G-code protocol."""

from src.robot.arm import ActionResult, ActionStatus, Arm, MovePiece, RemovePiece, PlaceReservePiece
from src.robot.scara_config import Point


class ScaraArm(Arm):
    def __init__(self, board, config, transport, *, reserve=None):
        self.config = config
        self.transport = transport
        self.pieces = dict(board.piece_map())
        self.reserve = dict(reserve or {})
        self.captured = {}
        self.position = config.reference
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
            for command in ("M18", "G92", "M17"):
                self.transport.command(command)
            self.ready = True
        except BaseException:
            self._stop()
            raise

    def sync_position(self, board):
        """Accept piece identities after a camera-confirmed human turn."""
        if self.faulted:
            raise RuntimeError("Arm needs recovery")
        self.pieces = dict(board.piece_map())

    def execute(self, action):
        if not self.ready or self.faulted:
            result = ActionResult(ActionStatus.EMERGENCY_STOP, "Arm uninitialized or requires recovery")
        else:
            try:
                source, target = self._resolve(action)
                commands = self._commands(source, target)
            except (ValueError, KeyError, TypeError) as error:
                result = ActionResult(ActionStatus.INVALID, str(error))
            else:
                try:
                    for command, point in commands:
                        self.transport.command(command)
                        if point is not None:
                            self.position = point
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
            return config.square(action.source, config.grip_z), config.square(action.target, config.release_z)
        if isinstance(action, RemovePiece):
            if action.square not in self.pieces or action.slot in self.captured or action.slot in self.reserve:
                raise ValueError("Invalid removal or occupied slot")
            return config.square(action.square, config.grip_z), config.slot(action.slot, config.release_z)
        if isinstance(action, PlaceReservePiece):
            if self.reserve.get(action.slot) != action.piece or action.target in self.pieces:
                raise ValueError("Reserve unavailable or target occupied")
            return config.slot(action.slot, config.grip_z), config.square(action.target, config.release_z)
        raise ValueError("Unknown action")

    def _commands(self, source, target):
        config = self.config
        commands = []
        current = self.position

        def move(point):
            nonlocal current
            # Validate rounded coordinates too: these are what Arduino will receive.
            point = Point(round(point.x, 3), round(point.y, 3), round(point.z, 3))
            config.check_segment(current, point)
            commands.append((f"G1 X{point.x:.3f} Y{point.y:.3f} Z{point.z:.3f} F{config.speed:.3f}", point))
            current = point

        move(Point(source.x, source.y, config.travel_z))
        commands.append(("M5", None))
        move(source)
        commands.append(("M3", None))
        move(Point(source.x, source.y, config.travel_z))
        move(Point(target.x, target.y, config.travel_z))
        move(target)
        commands.append(("M5", None))
        move(Point(target.x, target.y, config.travel_z))
        move(config.reference)
        return commands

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
