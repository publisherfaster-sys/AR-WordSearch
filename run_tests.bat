@echo off
rem Unit tests + environment check.
setlocal
cd /d "%~dp0"
call "%~dp0_env.bat" || (pause & exit /b 1)
"%PY%" tools\check_env.py
"%PY%" -m pytest -q tests
pause
