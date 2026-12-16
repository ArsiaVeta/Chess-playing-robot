"""Move a calibration between installations without reusing device or executable paths."""

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as ZlibError

import cv2

from src.robot.scara_config import BoardCalibration
from src.robot.workbench_settings import WorkbenchSettings
from src.vision.board_transform import load_calibration, read_image, save_calibration


_FILES = {"profile.json": 256_000, "arm.json": 16_000, "board.json": 16_000, "empty.png": 64_000_000}


def _validate(profile):
    if profile.map_path:
        BoardCalibration.from_file(profile.map_path, for_hardware=True, config=profile.arm)
    if profile.camera.corners or profile.camera.empty_photo:
        if not (profile.camera.corners and profile.camera.empty_photo):
            raise ValueError("Для копии камеры нужны углы и кадр пустой доски.")
        _, size = load_calibration(Path(profile.camera.corners))
        if size[0] * size[1] > 20_000_000 or max(size) > 16000:
            raise ValueError("Слишком большой кадр камеры для копии.")
        if read_image(profile.camera.empty_photo).shape[1::-1] != size:
            raise ValueError("Размер кадра отличается от калибровки камеры.")


def _portable(profile):
    return replace(
        profile, arm=replace(profile.arm, port="COM3"), map_path="",
        camera=replace(profile.camera, corners="", empty_photo=""),
        game=replace(profile.game, engine=replace(profile.game.engine, path="stockfish")),
    )


def _with_files(profile, folder):
    return replace(
        profile, map_path=str(folder / "arm.json") if (folder / "arm.json").exists() else "",
        camera=replace(profile.camera,
                       corners=str(folder / "board.json") if (folder / "board.json").exists() else "",
                       empty_photo=str(folder / "empty.png") if (folder / "empty.png").exists() else ""),
    )


def export_backup(profile, output):
    """Write a new file only. Include the anchors, not a stale route report."""
    _validate(profile)
    with TemporaryDirectory() as name:
        folder = Path(name)
        _portable(profile).save(folder / "profile.json")
        if profile.map_path:
            calibration = BoardCalibration.from_file(profile.map_path, for_hardware=True, config=profile.arm)
            data = {"version": 1, "source": "usb", "anchors": asdict(calibration)}
            # A legacy map has no verified geometry. Do not invent it during export.
            original = json.loads(Path(profile.map_path).read_text(encoding="utf-8-sig"))
            if "link_lengths_mm" in original:
                data["link_lengths_mm"] = original["link_lengths_mm"]
            (folder / "arm.json").write_text(json.dumps(data), encoding="utf-8")
        if profile.camera.corners:
            points, size = load_calibration(Path(profile.camera.corners))
            save_calibration(points, size, folder / "board.json")
            ok, png = cv2.imencode(".png", read_image(profile.camera.empty_photo))
            if not ok:
                raise ValueError("Не удалось скопировать снимок пустой доски.")
            (folder / "empty.png").write_bytes(png.tobytes())
        archive = folder / "calibration.zip"
        with ZipFile(archive, "x") as bundle:
            for member, limit in _FILES.items():
                source = folder / member
                if source.exists():
                    if source.stat().st_size > limit:
                        raise ValueError(f"Файл {member} слишком большой для копии.")
                    bundle.write(source, member, compress_type=ZIP_STORED if member == "empty.png" else ZIP_DEFLATED)
        # Exclusive creation also protects a user-selected file with a missing suffix.
        with Path(output).open("xb") as target:
            target.write(archive.read_bytes())


def _unpack(archive, folder):
    if Path(archive).stat().st_size > sum(_FILES.values()) + 64_000:
        raise ValueError("Размер архива превышает ограничение.")
    try:
        with ZipFile(archive) as bundle:
            names = bundle.namelist()
            if ("profile.json" not in names or len(set(names)) != len(names)
                    or not set(names) <= _FILES.keys()):
                raise ValueError("Неизвестный состав архива SCARA.")
            # Never extract arbitrary paths, links or executable files.
            for member in names:
                info = bundle.getinfo(member)
                if (info.file_size > _FILES[member] or info.flag_bits & 1
                        or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
                    raise ValueError(f"Недопустимый файл в копии. {member}")
                data = bundle.read(info)
                if member == "empty.png":
                    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
                        raise ValueError("Неверный формат снимка в копии.")
                    width, height = (int.from_bytes(data[i:i + 4], "big") for i in (16, 20))
                    if not 0 < width * height <= 20_000_000 or max(width, height) > 16000:
                        raise ValueError("Недопустимый размер снимка в копии.")
                (folder / member).write_bytes(data)
    except (BadZipFile, ZlibError, EOFError, NotImplementedError) as error:
        raise ValueError("Не удалось прочитать архив SCARA.") from error


@contextmanager
def imported_backup(archive, directory, current):
    """Validate in isolation and offer a commit callback for the confirmation dialog."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as name:
        folder = Path(name)
        _unpack(archive, folder)
        profile = _portable(WorkbenchSettings.load(folder, folder / "profile.json"))
        profile = replace(
            profile, arm=replace(profile.arm, port=current.arm.port),
            game=replace(profile.game, engine=replace(profile.game.engine, path=current.game.engine.path)),
        )
        (folder / "profile.json").unlink()
        preview = _with_files(profile, folder)
        _validate(preview)

        def accept():
            if not (preview.map_path or preview.camera.corners):
                return profile
            destination = directory / f"calibration-{uuid4().hex[:12]}"
            folder.rename(destination)
            return _with_files(profile, destination)

        yield preview, accept


def validated_settings(path):
    """Read an existing local backup without falling back to default settings."""
    if not path.is_file():
        raise ValueError("Предыдущая копия профиля отсутствует.")
    profile = WorkbenchSettings.load(path.parent, path)
    _validate(profile)
    return profile
