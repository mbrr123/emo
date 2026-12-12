@echo off
rem One-time setup of the EMOTE live demo. See scripts\windows\setup.ps1 and docs\live_demo.md.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\setup.ps1" %*
pause
