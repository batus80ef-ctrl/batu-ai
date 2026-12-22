@echo off
chcp 65001 > nul
cd /d "%~dp0"
start "Batu-AI WebUI Server" /min .\venv\Scripts\python.exe -m uvicorn web_ui:app --host 127.0.0.1 --port 8000
timeout /t 2 /nobreak > nul
start "" http://127.0.0.1:8000
