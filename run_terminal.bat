@echo off
title CrisisMind AI - Terminal Multi-Agent Execution Center
echo ========================================================================
echo  CrisisMind AI - Terminal Command & Multi-Agent Execution Center
echo ========================================================================
cd /d "%~dp0"

if exist venv\Scripts\python.exe (
    call venv\Scripts\activate.bat
    venv\Scripts\python.exe terminal_runner.py %*
) else (
    python terminal_runner.py %*
)
pause
