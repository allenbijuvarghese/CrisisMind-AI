@echo off
title CrisisMind AI - Individual Agent & Model Demonstration Suite
echo ========================================================================
echo  CrisisMind AI - Individual Agent & Model Demonstration Suite
echo ========================================================================
cd /d "%~dp0"

if exist venv\Scripts\python.exe (
    call venv\Scripts\activate.bat
    venv\Scripts\python.exe demo_individual_agents.py %*
) else (
    python demo_individual_agents.py %*
)
pause
