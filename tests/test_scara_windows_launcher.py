from pathlib import Path
import runpy
import subprocess
import sys

import setup_workbench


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


def test_setup_preserves_incompatible_venv(monkeypatch, tmp_path):
    env = tmp_path / ".venv"
    env.mkdir()
    existing = env / "existing.txt"
    existing.write_text("unchanged")
    monkeypatch.setattr(setup_workbench, "ROOT", tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    assert setup_workbench.main() == 1
    assert existing.read_text() == "unchanged"


def test_setup_targets_only_the_project_interpreter(monkeypatch, tmp_path):
    project = tmp_path / "Проект SCARA"
    python = project / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (project / ".venv" / "pyvenv.cfg").touch()
    monkeypatch.setattr(setup_workbench, "ROOT", project)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: calls.append((command, kw)))
    assert setup_workbench.main() == 0
    assert len(calls) == 3
    assert all(c[0] == str(python) and opts == {"cwd": project, "check": True} for c, opts in calls)
    assert calls[1][0][1:] == ["-m", "pip", "install", "--require-virtualenv", "-r", "requirements-calibration.txt"]
    assert calls[-1][0][-1] == "import src.robot.scara_calibration_app"
