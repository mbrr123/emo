@echo off
rem Local LLM for HAMILTON's agents: installs Ollama, pulls Qwen3 and benchmarks it. See scripts\windows\setup_llm.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\setup_llm.ps1" %*
pause
