"""Launch the calibration window from Windows Explorer."""

import ctypes
from pathlib import Path
import subprocess


def main():
    project = Path(__file__).resolve().parent
    python = project / ".venv" / "Scripts" / "pythonw.exe"
    try:
        subprocess.run(
            [str(python), "-B", "-c", "from PySide6 import QtWidgets; import chess, serial"],
            cwd=project, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.Popen([str(python), "-B", "-m", "src.robot.scara_calibration_app"], cwd=project)
    except (OSError, subprocess.CalledProcessError):
        ctypes.windll.user32.MessageBoxW(
            None,
            "В папке проекта нужна Windows-версия .venv с зависимостями из "
            "requirements-calibration.txt. Подготовка описана в README.",
            "Калибровка SCARA",
            0x10,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
