@echo off
rem Runs the application on the synthetic test video (no camera needed).
setlocal
cd /d "%~dp0"
call "%~dp0_env.bat" || (pause & exit /b 1)
"%PY%" -m ar_wordsearch --source data\synthetic_demo.mp4 --words words.txt --loop %*
if errorlevel 1 pause
