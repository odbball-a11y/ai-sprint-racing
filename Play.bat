@echo off
rem AI Sprint Racing: double-click to play.
rem The first time it sets itself up: it installs Python if this PC has none (from
rem Microsoft's winget, Python's official package), then the two add-ons the game needs
rem (pygame-ce and NumPy) into a .venv folder here.  After that it just starts the game.
cd /d "%~dp0"
title AI Sprint Racing
if exist ".venv\Scripts\python.exe" goto play

echo Setting up AI Sprint Racing (first time only, needs the internet)...
echo.
call :find_python
if not defined PY (
    echo Installing Python 3.13...
    winget install -e --id Python.Python.3.13 --scope user --silent --accept-package-agreements --accept-source-agreements
    call :find_python
)
if not defined PY (
    echo.
    echo Python could not be installed automatically.
    echo Install it from the page that opens ^(tick "Add python.exe to PATH"^), then run Play again.
    start "" https://www.python.org/downloads/
    pause
    exit /b 1
)
echo Using %PY%
%PY% -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Ready.

:play
if "%~1"=="--setup-only" exit /b 0
".venv\Scripts\python.exe" -m game %*
if errorlevel 1 pause
exit /b 0

:failed
echo.
echo Setting up went wrong (see above). Check the internet, then run Play again.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1

:find_python
set "PY="
for %%P in ("%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe") do (
    if not defined PY if exist %%P set "PY=%%~P"
)
if defined PY set "PY="%PY%"" & exit /b 0
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=py -3" && exit /b 0
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=python"
exit /b 0
