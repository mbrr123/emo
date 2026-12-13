@echo off
rem Collector voice agent: Piper voice download + pre-render every line, then say one test line.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install piper-tts==1.9.1 pathvalidate==3.3.1 --quiet
".venv\Scripts\python.exe" -m air.voiceagent fetch
".venv\Scripts\python.exe" -m air.voiceagent prerender
".venv\Scripts\python.exe" -m air.voiceagent say "Hello, this is Asha calling from AIR Finance. This is a sound check."
pause
