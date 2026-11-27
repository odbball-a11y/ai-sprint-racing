@echo off
rem AI Sprint Racing: double-click to get the newest version of the game.
rem Only the game itself is replaced (its code, tracks, pictures and the house rivals).
rem Your racers, settings, records and training are never touched.
cd /d "%~dp0"
title Update AI Sprint Racing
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
rem code: replaced exactly (old files removed); house rivals and pictures: added and updated
for %%F in (game sim ai tracks) do robocopy "%NEW%\%%F" "%%F" /MIR /NFL /NDL /NJH /NJS /NP >nul
for %%F in (assets house house_full) do robocopy "%NEW%\%%F" "%%F" /E /NFL /NDL /NJH /NJS /NP >nul
for %%F in (league.py requirements.txt README.md Play.bat config\options_needs.json) do copy /y "%NEW%\%%F" "%%F" >nul
copy /y "%NEW%\Update.bat" "Update.new.bat" >nul
rmdir /s /q "%TMPDIR%"
if exist ".venv\Scripts\python.exe" ".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
echo.
echo Updated. Your racers and settings were kept. Double-click Play to race.
pause
rem (replacing this file last, while it runs)
move /y "Update.new.bat" "Update.bat" >nul & exit /b 0
