@echo off
REM Starts the dashboard from Command Prompt or by double-clicking.
REM Passes any arguments through, e.g.:  run.bat -Model qwen2.5:7b
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
pause
