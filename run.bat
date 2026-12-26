@echo off
rem Live camera. Extra options are passed on, for example:
rem   run.bat --source 1            another camera
rem   run.bat --mirror --debug
rem   run.bat --words mywords.txt
setlocal
cd /d "%~dp0"
call "%~dp0_env.bat" || (pause & exit /b 1)
"%PY%" -m ar_wordsearch --source 0 --words words.txt %*
if errorlevel 1 pause
