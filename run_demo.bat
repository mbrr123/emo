@echo off
rem EMOTE live screen: opens http://localhost:8501 in your browser. Close this window to quit.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m air.dashboard %*
pause
