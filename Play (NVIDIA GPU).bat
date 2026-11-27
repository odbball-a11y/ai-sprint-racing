@echo off
rem AI Sprint Racing with training on an NVIDIA graphics card (much faster training).
rem The first time it also downloads NVIDIA's CUDA add-ons (several hundred MB).  On a PC
rem without an NVIDIA card it still works: training just stays on the processor.
cd /d "%~dp0"
title AI Sprint Racing (NVIDIA GPU)
if not exist ".venv\Scripts\python.exe" (
    echo First set up the game: running Play once...
    call "%~dp0Play.bat" --setup-only
    if not exist ".venv\Scripts\python.exe" exit /b 1
)
if not exist ".venv\gpu_ready.txt" (
    echo Downloading NVIDIA's CUDA add-ons for GPU training ^(first time only, a few minutes^)...
    ".venv\Scripts\python.exe" -m pip install -r requirements-gpu.txt
    if errorlevel 1 (
        echo.
        echo The GPU add-ons could not be installed. The game will train on the processor.
        pause
    ) else (
        echo installed> ".venv\gpu_ready.txt"
    )
)
".venv\Scripts\python.exe" -c "from ai import gpusim; import sys; sys.exit(0 if gpusim.available() else 1)" >nul 2>nul
if errorlevel 1 (
    echo No usable NVIDIA graphics card found: training will run on the processor.
) else (
    echo NVIDIA graphics card found: training runs on it.
)
set NARMING_GPU=1
".venv\Scripts\python.exe" -m game %*
if errorlevel 1 pause
exit /b 0
