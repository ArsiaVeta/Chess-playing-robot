from pathlib import Path
import runpy
import subprocess


def test_windows_launcher_uses_windowed_python_from_project(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    launcher = runpy.run_path(str(root / "SCARA Calibration.pyw"))
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", run)
    assert launcher["main"]() == 0
    python = str(root / ".venv" / "Scripts" / "pythonw.exe")
    assert calls[0][0][:3] == [python, "-B", "-c"]
    assert calls[1] == ([python, "-B", "-m", "src.robot.scara_calibration_app"], {"cwd": root})
