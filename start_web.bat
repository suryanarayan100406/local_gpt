@echo off
setlocal
cd /d "%~dp0"
echo Starting LocalChatGPT Web UI on http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" app:app --host 127.0.0.1 --port 8000
