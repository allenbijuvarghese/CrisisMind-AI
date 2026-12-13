@echo off
title CrisisMind AI - Kerala State Disaster Response Center
echo =======================================================
echo  Starting CrisisMind AI Server (Kerala EOC Edition)...
echo =======================================================
cd /d "%~dp0"

if exist venv\Scripts\python.exe (
    echo [OK] Using virtual environment (venv)...
    call venv\Scripts\activate.bat
    venv\Scripts\python.exe main.py
) else (
    echo [INFO] Virtual environment not found in venv folder. Running with system python...
    python main.py
)
pause
