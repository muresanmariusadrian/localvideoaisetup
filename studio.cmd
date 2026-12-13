@echo off
REM Unified CLI wrapper for Windows (preserves exact local Python 3.14 setup, falls back to .venv or PATH)
setlocal
set "REPO_ROOT=%~dp0"
set "CLI=%REPO_ROOT%.agents\skills\local-ai-video-studio\scripts\video_studio_cli.py"

if exist "%REPO_ROOT%.venv\Scripts\python.exe" (
    set "PY=%REPO_ROOT%.venv\Scripts\python.exe"
) else if exist "C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe" (
    set "PY=C:\Users\mures\AppData\Local\Python\pythoncore-3.14-64\python.exe"
) else (
    set "PY=python"
)

"%PY%" "%CLI%" %*
endlocal
