@echo off
setlocal
set OLLAMA_VULKAN=1
set OLLAMA_IGPU_ENABLE=1
set OLLAMA_KEEP_ALIVE=2m
set OLLAMA_MAX_LOADED_MODELS=1
set OLLAMA_FLASH_ATTENTION=1
echo Starting headless Ollama server (auto-unloads models after 2m idle for MATLAB)...
ollama serve
