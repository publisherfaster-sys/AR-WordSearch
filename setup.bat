@echo off
rem Only needed when the runtime\ folder is missing (source-only copy).
rem Creates a virtual environment in .venv and installs the libraries.
setlocal
cd /d "%~dp0"
if exist "runtime\python\python.exe" (
    echo The portable Python in runtime\ is already here - nothing to install.
    echo Just run run.bat
    pause
    exit /b 0
)
set "BASE="
where py >nul 2>nul && set "BASE=py -3"
if not defined BASE where python >nul 2>nul && set "BASE=python"
if not defined BASE (
    echo Python was not found. Install Python 3.9 or newer from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" in the installer, then run setup.bat again.
    pause
    exit /b 1
)
%BASE% -m venv .venv || (echo Could not create the virtual environment. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt || (echo Installation failed. & pause & exit /b 1)
".venv\Scripts\python.exe" tools\check_env.py
echo.
echo Setup finished. Start the application with run.bat
pause
