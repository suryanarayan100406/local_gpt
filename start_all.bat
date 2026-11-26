@echo off
setlocal
cd /d "%~dp0"
set OLLAMA_VULKAN=1
set OLLAMA_IGPU_ENABLE=1
set OLLAMA_KEEP_ALIVE=2m
set OLLAMA_MAX_LOADED_MODELS=1
set OLLAMA_FLASH_ATTENTION=1

echo Checking if Ollama is already running on port 11434...
powershell -NoProfile -Command "if (-not (Test-NetConnection -ComputerName 127.0.0.1 -Port 11434 -InformationLevel Quiet)) { Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Minimized }"
timeout /t 2 /nobreak >nul

echo Launching LocalChatGPT Web UI on http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" app:app --host 127.0.0.1 --port 8000
