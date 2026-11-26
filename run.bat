@echo off
title Animal Detection and Alert System
cd /d "%~dp0"
echo ========================================================
echo   Animal Detection and Real-time Alert System
echo ========================================================
echo   1. Launch Web Application (http://localhost:5000)
echo   2. Run Local Desktop Webcam / Image Detection
echo   3. Run Automated Self-Tests
echo ========================================================
set /p choice="Select an option (1, 2, or 3) [Default: 1]: "
if "%choice%"=="2" (
    python run.py
) else if "%choice%"=="3" (
    python run.py --test
) else (
    echo Starting Web Server on http://localhost:5000...
    start http://localhost:5000
    python run.py --web
)
pause
