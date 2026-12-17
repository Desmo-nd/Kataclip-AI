@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found in .venv\Scripts\python.exe
    pause
    exit /b 1
)
".venv\Scripts\python.exe" extract_solo.py %*
echo.
pause
