from io import StringIO
import json

import chess
import pytest

from src.robot.scara_arm import ScaraArm
from src.robot.scara_calibrate import build_report, main
from src.robot.scara_config import BoardCalibration, Point, ScaraConfig
from src.robot.scara_emulator import EmulatedSerial
from src.robot.serial_transport import SerialTransport


def test_rotated_grid_interpolates_all_cells_and_checks_transfers():
    calibration = BoardCalibration(Point(70, 30, -10), Point(126, 72, -17), Point(28, 86, -24))
    report = build_report(calibration, ScaraConfig())
    assert len(report["cells"]) == 64
    assert report["cells"]["e4"] == {"x": 84, "y": 78, "z": -20}
    assert report["cells"]["h8"] == {"x": 84, "y": 128, "z": -31}
    assert report["grid"] == {"file_step_mm": 10, "rank_step_mm": 10, "angle_degrees": 90}
    assert report["checks"] == {"reachable_cells": 64, "checked_pairs": 2016, "issues": []}


def test_trajectory_can_fail_between_two_reachable_squares():
    calibration = BoardCalibration(Point(-70, 0, -5), Point(70, 0, -5), Point(-70, 140, -5))
    checks = build_report(calibration, ScaraConfig())["checks"]
    assert checks["reachable_cells"] == 64
    assert any("a1 ↔ h1" in issue and "inner unreachable workspace" in issue for issue in checks["issues"])


def test_collinear_anchors_are_rejected():
    with pytest.raises(ValueError, match="прямой"):
        BoardCalibration(Point(10, 10, 0), Point(20, 20, -1), Point(30, 30, -2))


def test_cli_teaches_points_on_emulator_and_saves_loadable_map(tmp_path, monkeypatch, capsys):
    commands = "\n".join((
        "check", "x+", "x- 191.5", "y+ 280", "z- 1", "mark a1",
        "x- 245", "mark h1", "x+ 245", "y- 245", "mark a8", "map",
        "check", "save", "y+ 1", "mark a8", "save", "quit", "",
    ))
    monkeypatch.setattr("sys.stdin", StringIO(commands))
    output = tmp_path / "scara-board.json"
    assert main(["--emulator", "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "Запишите опорные точки" in printed
    assert "Point outside SCARA workspace" in printed
    assert "X=122.500 Y=280.000 Z=-1.000" in printed
    assert "2016/2016" in printed
    assert "Файл уже есть" in printed
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["cells"]["e4"] == {"x": -17.5, "y": 175, "z": -1}
    assert report["anchors"]["a8"] == {"x": 122.5, "y": 35, "z": -1}

    config_path = tmp_path / "scara.local.toml"
    config_path.write_text('[scara]\nsquare_size = 30\nboard_calibration = "scara-board.json"\n', encoding="utf-8")
    config = ScaraConfig.from_file(config_path)
    assert config.square(chess.E4, config.grip_z) == Point(-17.5, 175, config.grip_z)
    uncalibrated = ScaraConfig.from_file(config_path, load_calibration=False)
    assert uncalibrated.square(chess.E4, config.grip_z) != config.square(chess.E4, config.grip_z)


def test_jog_rejected_locally_and_timeout_does_not_confirm_target():
    class MissingCompletion(EmulatedSerial):
        drop_reply = False

        def _execute(self, command):
            if self.drop_reply and command == "M400":
                return None
            return super()._execute(command)

    config = ScaraConfig()
    peer = MissingCompletion(config)
    arm = ScaraArm(chess.Board(None), config, SerialTransport(peer, timeout=0.005))
    arm.initialize(reference_confirmed=True)
    sent = len(peer.commands)
    with pytest.raises(ValueError, match="outside SCARA workspace"):
        arm.jog(Point(315, 0, 0))
    assert len(peer.commands) == sent
    assert arm.jog(Point(300.00049, 0, 0)) == Point(300, 0, 0)

    peer.drop_reply = True
    with pytest.raises(TimeoutError):
        arm.jog(Point(299, 0, 0))
    assert arm.position == Point(300, 0, 0)
    assert peer.position == Point(299, 0, 0)
    assert arm.faulted and not peer.enabled


def test_usb_calibration_can_exit_before_enabling_axes(monkeypatch, tmp_path):
    config_path = tmp_path / "scara.local.toml"
    config_path.write_text("[scara]\n", encoding="utf-8")
    peer = EmulatedSerial(ScaraConfig())
    monkeypatch.setattr(SerialTransport, "open", lambda config: SerialTransport(peer))
    monkeypatch.setattr("sys.stdin", StringIO("yes\nno\n"))

    assert main(["--usb", "--config", str(config_path)]) == 0
    assert "G92" not in peer.commands and "M17" not in peer.commands
    assert not peer.enabled and peer.closed
