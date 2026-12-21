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


def test_any_three_noncollinear_squares_fit_rotated_plane():
    original = BoardCalibration(Point(70, 30, -10), Point(126, 72, -17), Point(28, 86, -24))
    samples = {name: original.square(chess.parse_square(name)) for name in ("b2", "d7", "h3")}
    fitted = BoardCalibration.fit(samples)
    assert fitted.anchors == samples
    assert all(fitted.square(sq) == original.square(sq) for sq in chess.SQUARES)
    with pytest.raises(ValueError, match="прямой"):
        BoardCalibration.fit(dict(zip(("a1", "c3", "h8"), samples.values())))
    with pytest.raises(ValueError, match="трёх"):
        BoardCalibration.fit({"b2": original.a1, "e3": original.h1})


def test_fourth_point_affects_grid_and_local_xy_reproduces_measurement(tmp_path):
    points = {"a1": Point(50, 20, 2), "h1": Point(120, 20, 2),
              "a8": Point(50, 90, 2), "h8": Point(124, 90, 6)}
    smooth = BoardCalibration.fit(points)
    local = BoardCalibration.fit(points, local_xy=True)
    assert smooth.square(chess.H8) == Point(123, 90, 5)
    assert local.square(chess.H8) == Point(124, 90, 5)
    assert local.square(chess.G7).x > smooth.square(chess.G7).x
    report = build_report(local, ScaraConfig())
    assert report["fit"]["rms_xy_mm"] == pytest.approx(1)
    assert report["cells"]["h8"]["x"] == 124
    assert report["checks"]["checked_pairs"] == 2016
    path = tmp_path / "many.json"
    path.write_text(json.dumps(report))
    assert BoardCalibration.from_file(path) == local
    assert ScaraConfig(board_calibration=local).square(chess.H8, -9) == Point(124, 90, -9)


def test_all_64_points_and_rejection_of_folded_or_invalid_maps(tmp_path):
    points = {name: Point(50 + 10*(i % 8), 20 + 10*(i // 8), 0)
              for i, name in enumerate(chess.SQUARE_NAMES)}
    fitted = BoardCalibration.fit(points, local_xy=True)
    assert [fitted.square(i) for i in chess.SQUARES] == list(points.values())
    with pytest.raises(ValueError, match="порядок"):
        BoardCalibration.fit(points | {"e4": Point(119, 80, 0)}, local_xy=True)
    with pytest.raises(ValueError, match="одинаковые XY"):
        BoardCalibration.fit(points | {"e4": points["h7"]})
    for invalid in ({"local_xy": "false"}, {"anchors": fitted.map_data()["anchors"] | {"b9": vars(points["a1"])}}):
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(fitted.map_data() | invalid))
        with pytest.raises(ValueError):
            BoardCalibration.from_file(path)


def test_xyz_map_reference_interpolation_and_reordered_json(tmp_path):
    anchors = {"h8": Point(120, 90, -20), "a1": Point(50, 20, -23),
               "h1": Point(120, 20, -23), "a8": Point(50, 90, -23)}
    xyz = BoardCalibration.fit(anchors, local_xy=True, local_z=True)
    for name, point in anchors.items():
        assert xyz.square(chess.parse_square(name)) == point
    assert xyz.z_offset(chess.A1) == -3 and xyz.z_offset(chess.H8) == 0
    assert -3 < xyz.z_offset(chess.G7) < 0
    assert xyz.square(chess.G7).z != xyz.plane(6, 6).z
    report = build_report(xyz, ScaraConfig(min_z=-90))
    assert report["version"] == 3 and report["diagnostics"]["a1"]["z_offset_mm"] == -3
    path = tmp_path / "xyz.json"
    path.write_text(json.dumps(report, sort_keys=True))
    loaded = BoardCalibration.from_file(path)
    assert loaded == xyz and next(iter(loaded.anchors)) == "h8"
    path.write_text(json.dumps(report | {"z_reference": "c3"}))
    with pytest.raises(ValueError, match="базовую"):
        BoardCalibration.from_file(path)


def test_xyz_move_heights_and_limits():
    from dataclasses import replace
    from src.robot.arm import MovePiece, RemovePiece, PlaceReservePiece
    from src.robot.scara_config import PieceHeights

    xyz = BoardCalibration.fit({"a1": Point(50, 20, -20), "h1": Point(120, 20, -22),
                                "a8": Point(50, 90, -17)}, local_xy=True, local_z=True)
    cfg = ScaraConfig(board_calibration=xyz, min_z=-75, travel_z=-3, grip_z=-54, release_z=-52,
                      piece_heights={"r": PieceHeights(grip_z=-55, release_z=-53)},
                      slots={"bin": (130, 20), "reserve": (130, 30)}, reserve={"reserve": "R"})
    board = chess.Board(None)
    rook = chess.Piece.from_symbol("R")
    board.set_piece_at(chess.H1, rook)
    peer = EmulatedSerial(cfg)
    arm = ScaraArm(board, cfg, SerialTransport(peer))
    arm.initialize(reference_confirmed=True)
    move = MovePiece(chess.H1, chess.A8)
    commands = arm.plan_trial(board, [move], xyz, speed=50)
    assert [c.position.z for c in commands if c.stage.startswith("Спуск")] == [-57, -50]
    assert all(c.position.z == -3 for c in commands if c.stage == "Перенос фигуры")
    assert arm._resolve(RemovePiece(chess.H1, "bin"))[1].z == -53
    assert arm._resolve(PlaceReservePiece(rook, "reserve", chess.A8))[0].z == -55
    arm.config = replace(cfg, min_z=-56)
    before = len(peer.commands)
    with pytest.raises(ValueError, match="поправкой"):
        arm.plan_trial(board, [move], xyz, speed=50)
    assert len(peer.commands) == before
    assert build_report(xyz, arm.config)["diagnostics"]["h1"]["issues"]
