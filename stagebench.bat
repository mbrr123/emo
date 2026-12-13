@echo off
rem Times EMOTE, the Qwen3 agents and the EMOTE supervisor on this machine (about 2-3 minutes).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m air.dashboard.stagebench %*
pause
