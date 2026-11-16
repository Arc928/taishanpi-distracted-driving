@echo off
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0verify_windows.py" %*
) else (
    echo [ERROR] .venv\Scripts\python.exe not found. Run setup_env.bat first.
    exit /b 1
)
exit /b %errorlevel%

