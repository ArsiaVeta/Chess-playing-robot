"""Launch the calibration window from Windows Explorer."""

import ctypes
from pathlib import Path
import subprocess


def main():
    project = Path(__file__).resolve().parent
    python = project / ".venv" / "Scripts" / "pythonw.exe"
    try:
        subprocess.run(
            [str(python), "-B", "-c",
             "import sys; sys.version_info >= (3, 11) or sys.exit(1); from PySide6 import QtWidgets"],
            cwd=project, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.Popen([str(python), "-B", "-m", "src.robot.scara_calibration_app"], cwd=project)
    except (OSError, subprocess.CalledProcessError):
        ctypes.windll.user32.MessageBoxW(
            None,
            "В папке проекта нужна Windows-версия .venv на Python 3.11 или новее. "
            "Запустите SCARA Setup.cmd или установите зависимости из requirements-calibration.txt.",
            "Калибровка SCARA",
            0x10,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
