"""One-time, user-invoked desktop setup. Keep installation inside this checkout."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    venv = ROOT / ".venv"
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    try:
        if not venv.exists():
            if sys.version_info < (3, 11):
                raise ValueError("Install Python 3.11 or newer before running setup.")
            subprocess.run([sys.executable, "-m", "venv", str(venv)], cwd=ROOT, check=True)
        if not python.is_file() or not (venv / "pyvenv.cfg").is_file():
            raise ValueError("The existing .venv is incomplete or belongs to a different operating system. "
                             "Move it to a backup location before running setup again.")
        subprocess.run([str(python), "-c",
                        "import sys; sys.exit(0 if sys.version_info >= (3,11) and sys.prefix != sys.base_prefix "
                        "else 'A local Python 3.11+ virtual environment is required.')"], cwd=ROOT, check=True)
        subprocess.run([str(python), "-m", "pip", "install", "--require-virtualenv",
                        "-r", "requirements-calibration.txt"], cwd=ROOT, check=True)
        subprocess.run([str(python), "-B", "-c", "import src.robot.scara_calibration_app"], cwd=ROOT, check=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"SCARA setup failed. {error}", file=sys.stderr)
        return 1
    print("SCARA is ready. Open SCARA Calibration to start the application.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
