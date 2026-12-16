import json
import math
from random import Random

import chess
import pytest

from src.robot.move_planner import plan_move
from src.robot.scara_calibrate import build_report
from src.robot.scara_config import BoardCalibration, Point, ScaraConfig
from src.robot.scara_geometry import check_joint_path, joint_angles
from src.robot.workbench_settings import CameraSettings, WorkbenchSettings


def test_extrema_match_dense_sampling_on_both_branches_and_across_wrap():
    rng = Random(501)
    for branch in (-1, 1):
        for link1, link2 in ((153, 161), (110, 75), (99, 99)):
            for _ in range(25):
                def point():
                    distance = rng.uniform(abs(link1 - link2) + 1, link1 + link2)
                    angle = rng.uniform(-math.pi, math.pi)
                    return Point(distance * math.cos(angle), distance * math.sin(angle), 0)

                start, end = point(), point()
                try:
                    ScaraConfig(link1=link1, link2=link2).check_segment(start, end)
                except ValueError:
                    continue
                angle = joint_angles(start.x, start.y, link1, link2, branch)[0] + math.tau
                peak, last = check_joint_path((start, end), link1, link2, branch, start_shoulder=angle)
                for index in range(1, 501):
                    x = start.x + (end.x - start.x) * index / 500
                    y = start.y + (end.y - start.y) * index / 500
                    sample, _ = joint_angles(x, y, link1, link2, branch)
                    angle += math.remainder(sample - angle, math.tau)
                    assert abs(angle) <= peak + 1e-8
                assert last == pytest.approx(angle, abs=1e-8)


@pytest.mark.parametrize("link", ["first", "second"])
def test_collision_between_samples_at_full_extension_is_not_skipped(link):
    x = 313.73
    shoulder, _ = joint_angles(x, 0, 153, 161, 1)
    jx, jy = 153 * math.cos(shoulder), 153 * math.sin(shoulder)
    px = jx / 2 if link == "first" else (jx + x) / 2
    config = ScaraConfig(posts={"pin": (px, jy / 2, 0.1, link)})
    target = Point(313, 0, 0)
    config.check_joint_path(config.reference, config.reference, 1)
    config.check_joint_path(target, target, 1)
    with pytest.raises(ValueError, match="pin"):
        config.check_joint_path(config.reference, target, 1)
    config.check_joint_path(config.reference, target, -1)


def test_diagnostics_and_calibration_provenance(tmp_path):
    calibration = BoardCalibration(Point(270.5, -115, 0), Point(271, 115, 0), Point(39.5, -118, 0))
    config = ScaraConfig(shoulder_limits=(-110, 110))
    report = build_report(calibration, config)
    assert report["diagnostics"]["h8"]["branches"] == [1]
    path = tmp_path / "renamed.json"
    path.write_text(json.dumps(report | {"source": "emulator"}))
    with pytest.raises(ValueError, match="реальной"):
        BoardCalibration.from_file(path, for_hardware=True)
    path.write_text(json.dumps(report | {"source": "usb"}))
    with pytest.raises(ValueError, match="звеньев"):
        BoardCalibration.from_file(path, config=ScaraConfig(link1=152.6))
    assert BoardCalibration.from_file(path, for_hardware=True, config=config) == calibration


@pytest.mark.parametrize("values", [
    {"speed": 251}, {"posts": []}, {"shoulder_limits": 10}, {"piece_heights": None},
    {"slots": {"x": 1}}, {"posts": {"x": False}}, {"slots": {"1": [100, 99], "2": [100.0001, 99]}},
])
def test_bad_mechanical_data_rejected_as_input_error(values):
    with pytest.raises(ValueError):
        ScaraConfig(**values)


@pytest.mark.parametrize("options", [
    {"stable_frames": 1}, {"consensus_agreement": 0.5}, {"consensus_seconds": 5},
    {"consensus_seconds": math.nan}, {"transition_threshold": 21}, {"fit_start": "false"},
    {"offset": None}, {"offset": [True, 0]}, {"offset": [0.21, 0]}, {"obstruction_area": 0},
    {"keep_unchanged_below": 0.1}, {"unknown": 42},
])
def test_camera_profile_rejects_unusable_parameters(options):
    with pytest.raises(ValueError):
        CameraSettings(options=options)


def test_previous_profile_backup_and_malformed_input(tmp_path):
    path = tmp_path / "workbench.local"
    first = WorkbenchSettings()
    first.save(path)
    WorkbenchSettings(map_path="board.json").save(path, backup=True)
    assert WorkbenchSettings.load(tmp_path, tmp_path / "workbench.local.bak.local") == first
    for invalid in ({"arm": None}, {"arm": {}, "game": []}, {"arm": {"posts": {"pin": 1}}}):
        content = json.dumps(invalid | {"version": 1})
        path.write_text(content)
        with pytest.raises(ValueError):
            WorkbenchSettings.load(tmp_path, path)
        assert path.read_text() == content


def test_reserve_cannot_be_chosen_as_empty_capture_slot():
    board = chess.Board("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    plan = plan_move(board, chess.Move.from_uci("a7b8q"), capture_slots=("queen", "rook", "pawn"),
                     reserve={"queen": chess.Piece.from_symbol("Q")})
    assert [action.slot for action in plan.actions] == ["rook", "pawn", "queen"]
