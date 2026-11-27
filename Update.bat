@echo off
rem AI Sprint Racing: double-click to get the newest version of the game (the game's own
rem UPDATES button, on the main menu, does the same).  Only the game itself is replaced
rem (its code, tracks, pictures and the house rivals).  Your racers, their training and
rem history, settings and records are never touched.
cd /d "%~dp0"
title Update AI Sprint Racing
set "AISR_FROM_BAT=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "from game import updater; print(updater.update())"
    if not errorlevel 1 goto done
)
rem Not set up yet (or the game's own updater failed): fetch and copy the files directly.
set "REPO=odbball-a11y/ai-sprint-racing"
set "TMPDIR=%TEMP%\ai-sprint-racing-update"
if exist "%TMPDIR%" rmdir /s /q "%TMPDIR%"
mkdir "%TMPDIR%"
echo Downloading the newest version...
powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing 'https://github.com/%REPO%/archive/refs/heads/main.zip' -OutFile '%TMPDIR%\game.zip'; Expand-Archive '%TMPDIR%\game.zip' '%TMPDIR%' -Force"
if errorlevel 1 (
    echo Could not download it. Check the internet and try again.
    pause
    exit /b 1
)
for /d %%D in ("%TMPDIR%\*-main") do set "NEW=%%D"
for %%F in (game sim ai tracks) do robocopy "%NEW%\%%F" "%%F" /MIR /NFL /NDL /NJH /NJS /NP >nul
for %%F in (assets house house_full) do robocopy "%NEW%\%%F" "%%F" /E /NFL /NDL /NJH /NJS /NP >nul
for %%F in (league.py requirements.txt requirements-gpu.txt README.md Play.bat release.json .gitattributes config\options_needs.json) do if exist "%NEW%\%%F" copy /y "%NEW%\%%F" "%%F" >nul
if exist "%NEW%\Play (NVIDIA GPU).bat" copy /y "%NEW%\Play (NVIDIA GPU).bat" "Play (NVIDIA GPU).bat" >nul
copy /y "%NEW%\Update.bat" "Update.new.bat" >nul
rmdir /s /q "%TMPDIR%"
if exist ".venv\Scripts\python.exe" ".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet

:done
echo.
echo Updated. Your racers and settings were kept. Double-click Play to race.
pause
if exist "Update.new.bat" move /y "Update.new.bat" "Update.bat" >nul & exit /b 0
exit /b 0
