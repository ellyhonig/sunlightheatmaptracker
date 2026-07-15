@echo off
REM ============================================================
REM   Backyard Sun Heat Map - capture daemon
REM   Double-click to capture webcam frames during daylight.
REM   KEEP THIS WINDOW OPEN. Close it (or press Ctrl+C) to stop.
REM   It sleeps overnight and resumes at sunrise on its own.
REM ============================================================
cd /d "%~dp0"
title Sun Heat Map - CAPTURING (keep open)

set PY=.venv\Scripts\python.exe
if not exist "%PY%" (
  echo Could not find the Python environment at "%PY%".
  echo Run setup first ^(see README.md^).
  pause
  exit /b 1
)

echo Capturing frames from your webcam during daylight hours.
echo Keep this window open. Close it to stop capturing.
echo Do NOT open the Windows Camera app / Zoom / Teams while this runs.
echo.
"%PY%" -m suntrack.capture

echo.
echo Capture stopped.
pause
