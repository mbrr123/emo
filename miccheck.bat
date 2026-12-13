@echo off
rem Five-second microphone check: speak normally while it records.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m air.dashboard.miccheck --list
".venv\Scripts\python.exe" -m air.dashboard.miccheck %*
pause
