@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found in .venv\Scripts\python.exe
    pause
    exit /b 1
)
echo Stopping any previous Director server on port 8765...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8765" ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)
echo Starting Director Web Dashboard at http://127.0.0.1:8765 ...
echo Close this window to stop the server.
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m uvicorn director.server:app --host 127.0.0.1 --port 8765
pause
