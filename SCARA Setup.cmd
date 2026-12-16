@echo off
setlocal
pushd "%~dp0" || exit /b 1
where py >nul 2>nul
if errorlevel 1 (
    python setup_workbench.py
) else (
    py -3 setup_workbench.py
)
set "result=%errorlevel%"
popd
pause
exit /b %result%
