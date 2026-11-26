# LocalChatGPT — Ultra-Light Ollama Web Workspace

A lightweight, self-hosted ChatGPT-like web app built for **16 GB RAM laptops** running alongside **MATLAB**.

## Configured Models & Memory Profile
- **`qwen3.5:0.8b`** (~1.3 GB): Ultra-light vision + tool calling, best while MATLAB is running heavy workloads.
- **`qwen3.5:2b`** (~2.7 GB): Best daily driver for image OCR, JSON/CSV table extraction, tool calling, and MATLAB debugging.
- **`all-minilm`** (~45 MB): Local RAG embedding model (auto-unloads immediately after indexing).

## Configured Ollama Environment Variables (User Scope)
- `OLLAMA_VULKAN=1` & `OLLAMA_IGPU_ENABLE=1` (Intel Core Ultra 7 155H iGPU Vulkan offload)
- `OLLAMA_KEEP_ALIVE=2m` (auto-unloads models after 2 minutes idle so MATLAB gets RAM back)
- `OLLAMA_MAX_LOADED_MODELS=1`
- `OLLAMA_FLASH_ATTENTION=1`

## How to Run Whenever You Want
- **Start Web UI only** (and start Ollama yourself or via the UI **Start Ollama** button):
  Double-click `start_web.bat` (opens `http://127.0.0.1:8000`).
- **Start Ollama headless manually**:
  Double-click `start_ollama.bat` or run `ollama serve`.
- **Start both together**:
  Double-click `start_all.bat`.

## Supported Features
- **Image upload / Ctrl+V paste / drag-and-drop**: Auto-resized (`<=1024px`) for low vision RAM.
- **Document upload & extraction**: `.pdf` (with scanned-page vision fallback), `.docx`, `.xlsx`, `.csv`, `.m`, `.py`, `.txt`, `.md`, `.json`.
- **Tool calling**: `safe_calculator`, `read_document_page`, `search_documents`, `list_uploaded_documents`, `extract_structured_json` (with 1-click JSON & CSV downloads).
- **Local RAG with citations**: Chunked in SQLite + NumPy cosine/keyword hybrid search with clickable page citations.
- **MATLAB RAM protection**: `think: false` default (`Deep Think` toggle available), `4K` context cap (`8K` optional), and **Free RAM** button (`keep_alive: 0`).
