@echo off
setlocal
cd /d "%~dp0"

echo [1/3] Checking Python...
where py >nul 2>nul
if errorlevel 1 (
    echo Python Launcher "py" was not found.
    echo Install Python 3.11 or newer, then run this file again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [2/3] Creating virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo [2/3] Installing requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed. Check network and error messages above.
    pause
    exit /b 1
)

echo [3/3] Starting local web server...
start "PhotoSet Organizer Server" cmd /k ""%CD%\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8765"
echo Waiting for server startup...
timeout /t 4 /nobreak >nul
start "" http://127.0.0.1:8765
echo Browser opened. Keep the server window open while using the app.
pause
