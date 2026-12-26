@echo off
rem Opens camera 0 for two seconds and prints its resolution and speed.
setlocal
cd /d "%~dp0"
call "%~dp0_env.bat" || (pause & exit /b 1)
"%PY%" tools\check_env.py --camera 0
pause
