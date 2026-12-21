from pathlib import Path
from dataclasses import replace
import json
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from src.chess_core.engine import EngineConfig
from src.robot.scara_config import BoardCalibration, ScaraConfig
from src.robot.workbench_backup import export_backup, imported_backup
from src.robot.workbench_settings import CameraSettings, GameSettings, WorkbenchSettings
from src.vision.board_transform import load_calibration, read_image, save_calibration


def test_portable_calibration_import_uses_local_paths_and_unique_files(tmp_path):
    source = tmp_path / "шахматы"
    source.mkdir()
    photo, corners, board = source / "пустая.png", source / "board.json", source / "arm.json"
    points = [[0, 199], [199, 199], [199, 0], [0, 0]]
    save_calibration(points, (200, 200), corners)
    frame = np.full((200, 200, 3), 127, dtype=np.uint8)
    photo.write_bytes(cv2.imencode(".png", frame)[1].tobytes())
    board.write_text(json.dumps({"version": 1, "source": "usb", "link_lengths_mm": [153, 161], "anchors": {
        "a1": {"x": 270.5, "y": -115, "z": 0}, "h1": {"x": 271, "y": 115, "z": 0},
        "a8": {"x": 39.5, "y": -118, "z": 0}}}))
    old = WorkbenchSettings(
        arm=ScaraConfig(port="/dev/cu.device"), map_path=str(board),
        camera=CameraSettings(index=1, calibrated_index=1, corners=str(corners), empty_photo=str(photo)),
        game=GameSettings(use_stockfish=True, engine=EngineConfig("/Users/local/engine", depth=15)),
    )
    local = WorkbenchSettings(arm=ScaraConfig(port="COM11"), game=GameSettings(engine=EngineConfig("local.exe")))
    archive = tmp_path / "settings.zip"
    export_backup(old, archive)
    with pytest.raises(FileExistsError):
        export_backup(old, archive)
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {"board.json", "empty.png", "arm.json", "profile.json"}
        assert b"/dev/cu." not in bundle.read("profile.json") and b"/Users/" not in bundle.read("profile.json")
    original = BoardCalibration.from_file(board)
    target = tmp_path / "new"
    with imported_backup(archive, target, local) as (preview, _):
        assert preview.arm.port == "COM11" and preview.game.engine.path == "local.exe"
        assert preview.game.engine.depth == 15
    assert not list(target.iterdir())
    for _ in range(2):
        with imported_backup(archive, target, local) as (_, accept):
            profile = accept()
        assert BoardCalibration.from_file(profile.map_path) == original
        assert load_calibration(profile.camera.corners)[0].tolist() == points
        assert np.array_equal(read_image(profile.camera.empty_photo), frame)
    assert len(list(target.iterdir())) == 2 and board.exists() and photo.exists()
    with pytest.raises(ValueError, match="Сверьте длины"):
        export_backup(replace(old, arm=ScaraConfig(link2=170)), tmp_path / "bad.zip")


@pytest.mark.parametrize("filename, payload", [
    ("../outside", b"no"), ("other.txt", b"no"), ("arm.json", b"{}"), ("board.json", b"bad"),
    ("empty.png", b"bad"), ("arm.json", b"x" * 17000),
])
def test_malformed_backup_cannot_replace_files(tmp_path, filename, payload):
    current = WorkbenchSettings()
    path = tmp_path / "profile.local"
    current.save(path)
    archive = tmp_path / "bad.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.write(path, "profile.json")
        bundle.writestr(filename, payload)
    with pytest.raises(ValueError):
        with imported_backup(archive, tmp_path / "data", current):
            pytest.fail("invalid archive accepted")
    assert not list((tmp_path / "data").iterdir()) and not (tmp_path / "outside").exists()


@pytest.mark.parametrize("xyz", [False, True])
def test_backup_keeps_measured_squares_and_local_corrections(tmp_path, xyz):
    from src.robot.scara_config import Point

    fitted = BoardCalibration.fit({"b2": Point(50, 30, 0), "b7": Point(50, 80, 0),
                                   "g2": Point(100, 30, 0), "g7": Point(102, 80, 0)}, local_xy=True, local_z=xyz)
    path = tmp_path / "arm.json"
    path.write_text(json.dumps(fitted.map_data() | {"source": "usb"}))
    archive = tmp_path / "backup.zip"
    export_backup(WorkbenchSettings(map_path=str(path)), archive)
    with ZipFile(archive) as bundle:
        restored = Path(bundle.extract("arm.json", tmp_path / "restored"))
    assert BoardCalibration.from_file(restored) == fitted
