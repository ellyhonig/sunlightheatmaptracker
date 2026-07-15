@echo off
REM ============================================================
REM   Backyard Sun Heat Map - dashboard launcher
REM   Double-click this to analyze new days, start the local
REM   web app, and open it in your default browser.
REM ============================================================
cd /d "%~dp0"

set PY=.venv\Scripts\python.exe
if not exist "%PY%" (
  echo Could not find the Python environment at "%PY%".
  echo Run setup first ^(see README.md^).
  pause
  exit /b 1
)

echo.
echo [1/3] Analyzing any newly captured days...
"%PY%" -m suntrack.analyze --all

echo.
echo [2/3] Starting the dashboard server in its own window...
start "Sun Heat Map - server (leave open)" "%PY%" -m suntrack.app

echo.
echo [3/3] Opening your browser...
timeout /t 4 /nobreak >nul
start "" "http://127.0.0.1:5000"

echo.
echo Done. The dashboard is at http://127.0.0.1:5000
echo Close the "server" window to stop the dashboard.
timeout /t 3 /nobreak >nul
exit /b 0
