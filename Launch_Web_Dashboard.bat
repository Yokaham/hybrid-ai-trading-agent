@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m hybrid_agent.cli web --host 127.0.0.1 --port 8000
pause
