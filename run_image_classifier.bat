@echo off
title CrisisMind AI - Computer Vision Image Classifier
echo ========================================================================
echo   CrisisMind AI - Computer Vision Disaster Image Classifier CLI
echo ========================================================================
cd /d "%~dp0"

if exist venv\Scripts\python.exe (
    call venv\Scripts\activate.bat
    venv\Scripts\python.exe classify_image.py %*
) else (
    python classify_image.py %*
)
pause
