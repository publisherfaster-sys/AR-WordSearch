@echo off
rem Finds the Python environment of this project and stores it in %PY%.
rem 1) the portable Python shipped in runtime\  2) a virtual environment made by setup.bat
set "PY="
if exist "%~dp0runtime\python\python.exe" set "PY=%~dp0runtime\python\python.exe"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY (
    echo No Python environment found in this folder.
    echo Run setup.bat first ^(needs Python 3.9+ and an internet connection^).
    exit /b 1
)
exit /b 0
