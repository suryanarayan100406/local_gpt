"""FastAPI server providing a lightweight ChatGPT-like web UI backed by local Ollama."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import db
import extractors
import rag
import tools

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SCANNED_DIR = db.DATA_DIR / "scanned"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("DEFAULT_OLLAMA_MODEL", "qwen3.5:2b")

MAX_TOOL_ROUNDS = 4
DEFAULT_NUM_CTX = 4096
DEFAULT_KEEP_ALIVE = "2m"

# Cache Ollama /api/show capability flags per model name to avoid extra round-trips
_MODEL_CAPABILITIES_CACHE: dict[str, set[str]] = {}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    SCANNED_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="LocalChatGPT (Ultra-Light Ollama UI)",
    version="1.0.0",
    lifespan=lifespan,
)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConversationCreate(BaseModel):
    title: str = "New chat"
    model: str = DEFAULT_MODEL


class ConversationUpdate(BaseModel):
    title: str | None = None
    model: str | None = None


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = Field(default="")
    model: str = DEFAULT_MODEL
    think: bool = False
    use_tools: bool = True
    use_rag: bool = True
    num_ctx: int = Field(default=DEFAULT_NUM_CTX, ge=1024, le=32768)
    keep_alive: str = DEFAULT_KEEP_ALIVE
    doc_ids: list[str] = Field(default_factory=list)
    images: list[dict[str, Any]] = Field(default_factory=list)


class UnloadRequest(BaseModel):
    model: str | None = None


def _sse(event_type: str, payload: dict[str, Any]) -> str:
    """Format a JSON payload as a Server-Sent Event data frame."""
    return f"data: {json.dumps({'type': event_type, **payload}, ensure_ascii=False)}\n\n"


async def _get_model_capabilities(client: httpx.AsyncClient, model: str) -> set[str]:
    """Query Ollama /api/show (cached) to learn whether a model supports vision, tools, or thinking."""
    if model in _MODEL_CAPABILITIES_CACHE:
        return _MODEL_CAPABILITIES_CACHE[model]
    caps: set[str] = set()
    try:
        resp = await client.post(f"{OLLAMA_BASE_URL}/api/show", json={"model": model}, timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            raw_caps = data.get("capabilities") or []
            caps = {str(c).lower() for c in raw_caps}
    except Exception:
        pass
    if caps:
        _MODEL_CAPABILITIES_CACHE[model] = caps
    return caps


def _build_system_prompt(
    docs_attached: list[dict[str, Any]],
    rag_hits: list[dict[str, Any]],
    tools_enabled: bool,
) -> str:
    """Construct a concise system prompt tailored for small models (0.8B/2B) and MATLAB workflows."""
    lines = [
        "You are a fast, accurate local AI assistant running on the user's laptop.",
        "Be concise, factual, and never invent file contents or numbers you did not observe.",
        "Format code cleanly in fenced markdown blocks (use ```matlab for MATLAB code) and tables in Markdown.",
    ]
    if tools_enabled:
        lines.append(
            "Only call a tool when strictly required (e.g. multi-step math via safe_calculator, reading an unread page via read_document_page, "
            "searching missing docs via search_documents, or saving structured rows via extract_structured_json). "
            "If the answer is already in the provided excerpts, answer directly without calling tools."
        )
    if docs_attached:
        doc_lines = [
            f"- doc_id={d['id']} | filename={d['filename']} | pages={d['page_count']} | {d['summary'][:180]}"
            for d in docs_attached
        ]
        lines.append("Documents available in context:\n" + "\n".join(doc_lines))
    if rag_hits:
        ctx_blocks = []
        for idx, hit in enumerate(rag_hits, start=1):
            ctx_blocks.append(
                f"[{idx}] Source: {hit['filename']} ({hit['label']}, page {hit['page_number']})\n{hit['text']}"
            )
        lines.append(
            "Relevant document excerpts (cite sources inline like [filename, p. X]):\n"
            + "\n\n".join(ctx_blocks)
        )
    return "\n\n".join(lines)


def _strip_data_url_prefix(b64_or_data_url: str) -> str:
    """Return raw base64 payload without any data:image/...;base64, header."""
    if "," in b64_or_data_url and b64_or_data_url.startswith("data:"):
        return b64_or_data_url.split(",", 1)[1]
    return b64_or_data_url


def _auto_title(message: str, doc_names: list[str], image_count: int) -> str:
    """Generate a compact conversation title from the first user prompt."""
    clean = " ".join(message.strip().split())
    if clean:
        return (clean[:46] + "...") if len(clean) > 46 else clean
    if doc_names:
        return f"Docs: {doc_names[0][:36]}"
    if image_count:
        return "Image analysis"
    return "New chat"


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page ChatGPT-like web interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    """Return lightweight app health check."""
    return {"status": "ok"}


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    """Check Ollama server availability, installed models, capabilities, and loaded RAM usage."""
    installed: list[dict[str, Any]] = []
    loaded: list[dict[str, Any]] = []
    online = False
    error_msg = ""

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            tags_resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if tags_resp.status_code == 200:
                online = True
                raw_models = tags_resp.json().get("models") or []
                for m in raw_models:
                    name = m.get("name", "")
                    if not name:
                        continue
                    caps = await _get_model_capabilities(client, name)
                    # Skip pure embedding models in chat model selector
                    if "embedding" in caps or "minilm" in name.lower() or "embed" in name.lower():
                        continue
                    installed.append(
                        {
                            "name": name,
                            "size_gb": round((m.get("size") or 0) / (1024**3), 2),
                            "capabilities": sorted(caps),
                        }
                    )

            ps_resp = await client.get(f"{OLLAMA_BASE_URL}/api/ps")
            if ps_resp.status_code == 200:
                for m in ps_resp.json().get("models") or []:
                    loaded.append(
                        {
                            "name": m.get("name", ""),
                            "size_gb": round((m.get("size") or 0) / (1024**3), 2),
                            "size_vram_gb": round((m.get("size_vram") or 0) / (1024**3), 2),
                            "expires_at": m.get("expires_at", ""),
                        }
                    )
    except Exception as exc:
        error_msg = str(exc)

    # Sort recommended ultra-light models to the top
    preferred_order = {"qwen3.5:2b": 0, "qwen3.5:0.8b": 1, "gemma3:4b-it-qat": 2}
    installed.sort(key=lambda item: (preferred_order.get(item["name"], 50), item["size_gb"], item["name"]))

    return {
        "ollama_online": online,
        "ollama_url": OLLAMA_BASE_URL,
        "error": error_msg,
        "installed_models": installed,
        "loaded_models": loaded,
        "default_model": DEFAULT_MODEL,
        "recommended_models": ["qwen3.5:2b", "qwen3.5:0.8b"],
    }


@app.post("/api/ollama/unload")
async def unload_models(req: UnloadRequest | None = None) -> dict[str, Any]:
    """Immediately unload loaded Ollama models (keep_alive=0) to free RAM for MATLAB."""
    unloaded: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            targets: list[str] = []
            if req and req.model:
                targets = [req.model]
            else:
                ps_resp = await client.get(f"{OLLAMA_BASE_URL}/api/ps")
                if ps_resp.status_code == 200:
                    targets = [m.get("name", "") for m in (ps_resp.json().get("models") or []) if m.get("name")]

            for model_name in targets:
                await client.post(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={"model": model_name, "messages": [], "keep_alive": 0},
                )
                unloaded.append(model_name)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not reach Ollama: {exc}") from exc

    return {"unloaded": unloaded}


@app.post("/api/ollama/start")
async def start_ollama_server() -> dict[str, Any]:
    """Launch `ollama serve` detached with MATLAB-safe low-RAM environment settings if not already running."""
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if r.status_code == 200:
                return {"started": False, "already_running": True}
    except Exception:
        pass

    env = os.environ.copy()
    env.setdefault("OLLAMA_VULKAN", "1")
    env.setdefault("OLLAMA_IGPU_ENABLE", "1")
    env.setdefault("OLLAMA_KEEP_ALIVE", "2m")
    env.setdefault("OLLAMA_MAX_LOADED_MODELS", "1")
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")

    creation_flags = 0
    if sys.platform == "win32":
        creation_flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW

    try:
        subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="ollama executable not found on PATH") from exc

    return {"started": True, "already_running": False}


@app.get("/api/conversations")
def list_conversations_route() -> list[dict[str, Any]]:
    """List saved chat conversations."""
    return db.list_conversations()


@app.post("/api/conversations")
def create_conversation_route(payload: ConversationCreate) -> dict[str, Any]:
    """Create a new chat conversation."""
    return db.create_conversation(title=payload.title, model=payload.model)


@app.get("/api/conversations/{conv_id}")
def get_conversation_route(conv_id: str) -> dict[str, Any]:
    """Fetch a conversation and its full message history."""
    conv = db.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"conversation": conv, "messages": db.get_messages(conv_id)}


@app.patch("/api/conversations/{conv_id}")
def update_conversation_route(conv_id: str, payload: ConversationUpdate) -> dict[str, Any]:
    """Rename a conversation or update its default model."""
    if not db.get_conversation(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.update_conversation(conv_id, title=payload.title, model=payload.model)
    return db.get_conversation(conv_id) or {}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation_route(conv_id: str) -> dict[str, bool]:
    """Delete a conversation."""
    if not db.delete_conversation(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True}


@app.get("/api/documents")
def list_documents_route() -> list[dict[str, Any]]:
    """List all uploaded documents."""
    return db.list_documents()


@app.get("/api/documents/{doc_id}")
def get_document_route(doc_id: str) -> dict[str, Any]:
    """Return metadata and extracted pages for a document."""
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"document": doc, "pages": db.get_document_pages(doc_id)}


@app.delete("/api/documents/{doc_id}")
def delete_document_route(doc_id: str) -> dict[str, bool]:
    """Delete a document and any rendered scanned page images."""
    if not db.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    for img_file in SCANNED_DIR.glob(f"{doc_id}_p*.png"):
        img_file.unlink(missing_ok=True)
    for img_file in SCANNED_DIR.glob(f"{doc_id}_p*.jpg"):
        img_file.unlink(missing_ok=True)
    return {"deleted": True}


@app.post("/api/upload/image")
async def upload_image_route(file: UploadFile = File(...)) -> dict[str, Any]:
    """Resize and base64-encode an uploaded image for low-memory vision chat."""
    filename = file.filename or "image.png"
    ext = Path(filename).suffix.lower()
    if ext not in extractors.IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '{ext}'. Allowed: {', '.join(sorted(extractors.IMAGE_EXTENSIONS))}",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image file")
    processed = extractors.process_image_bytes(raw, max_side=1024)
    return {"filename": filename, **processed}


@app.post("/api/upload/document")
async def upload_document_route(
    file: UploadFile = File(...),
    embed: bool = Form(default=True),
) -> dict[str, Any]:
    """Extract text/tables from an uploaded document, chunk it, and optionally index embeddings."""
    filename = file.filename or "document.txt"
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty document file")

    try:
        extracted = extractors.extract_document(filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    doc_id = str(uuid.uuid4())
    pages = extracted["pages"]
    chunks = rag.chunk_pages(pages)

    indexed_embeddings = False
    if embed and chunks:
        vectors = await rag.embed_texts([c["text"] for c in chunks], unload_after=True)
        if vectors is not None and len(vectors) == len(chunks):
            for chunk, vec in zip(chunks, vectors):
                chunk["embedding"] = vec
            indexed_embeddings = True

    scanned_images: list[dict[str, Any]] = []
    if extracted["file_type"] == "pdf" and any(p.get("is_scanned") for p in pages):
        rendered = extractors.render_pdf_scanned_pages(raw, max_pages=3, dpi=140)
        for item in rendered:
            ext_img = "png" if item["mime"] == "image/png" else "jpg"
            out_path = SCANNED_DIR / f"{doc_id}_p{item['page_number']}.{ext_img}"
            out_path.write_bytes(base64.b64decode(item["base64"]))
            scanned_images.append(
                {
                    "page_number": item["page_number"],
                    "filename": f"{filename} (p.{item['page_number']})",
                    "data_url": item["data_url"],
                    "base64": item["base64"],
                }
            )

    saved = db.save_document(
        doc_id=doc_id,
        filename=extracted["filename"],
        file_type=extracted["file_type"],
        size_bytes=extracted["size_bytes"],
        summary=extracted["summary"],
        pages=pages,
        chunks=chunks,
        indexed_embeddings=indexed_embeddings,
    )
    saved["scanned_images"] = scanned_images
    saved["preview_text"] = pages[0]["text"][:600] if pages else ""
    return saved


@app.post("/api/extract")
async def direct_extract_route(
    file: UploadFile = File(...),
    schema_hint: str = Form(default="key fields, dates, totals, and line items"),
    model: str = Form(default=DEFAULT_MODEL),
) -> JSONResponse:
    """One-shot structured JSON extraction endpoint for an uploaded document or image."""
    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")

    images_b64: list[str] = []
    text_block = ""
    if ext in extractors.IMAGE_EXTENSIONS:
        img = extractors.process_image_bytes(raw, max_side=1024)
        images_b64.append(img["base64"])
    else:
        doc = extractors.extract_document(filename, raw)
        joined = "\n\n".join(f"[{p['label']}]\n{p['text']}" for p in doc["pages"])
        text_block = joined[:10000]

    prompt = (
        f"Extract structured JSON from the attached file ({filename}). "
        f"Target fields/structure: {schema_hint}. "
        "Return ONLY valid JSON with keys: 'title', 'fields', 'records' (an array of objects)."
    )
    if text_block:
        prompt += f"\n\nDocument text:\n{text_block}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, **({"images": images_b64} if images_b64 else {})}],
        "think": False,
        "stream": False,
        "format": "json",
        "keep_alive": DEFAULT_KEEP_ALIVE,
        "options": {"num_ctx": DEFAULT_NUM_CTX, "temperature": 0.1},
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=resp.text)
            raw_content = resp.json().get("message", {}).get("content", "{}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unavailable: {exc}") from exc

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        parsed = {"raw": raw_content}
    return JSONResponse({"filename": filename, "model": model, "extraction": parsed})


@app.post("/api/chat")
async def chat_stream_route(req: ChatRequest) -> StreamingResponse:
    """Stream a ChatGPT-like turn with vision, RAG context, thinking toggle, and tool calls."""
    conv_id = req.conversation_id
    if not conv_id:
        conv = db.create_conversation(title="New chat", model=req.model)
        conv_id = conv["id"]
    else:
        conv = db.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

    attached_docs: list[dict[str, Any]] = []
    for doc_id in req.doc_ids:
        doc = db.get_document(doc_id)
        if doc:
            attached_docs.append(doc)

    # Auto-retrieve relevant chunks when RAG is enabled and docs exist
    rag_hits: list[dict[str, Any]] = []
    if req.use_rag:
        target_doc_ids = [d["id"] for d in attached_docs] if attached_docs else None
        all_docs = attached_docs or db.list_documents()
        if all_docs:
            # If user attached small doc(s) directly and query is generic ("summarize"), ensure page 1 is also surfaced
            rag_hits = await rag.retrieve_relevant_chunks(
                req.message or "summary overview key points",
                doc_ids=target_doc_ids,
                top_k=4,
            )
            if attached_docs and sum(d["char_count"] for d in attached_docs) <= 6000:
                rag_hits = []
                for adoc in attached_docs:
                    for p in db.get_document_pages(adoc["id"]):
                        rag_hits.append(
                            {
                                "doc_id": adoc["id"],
                                "filename": adoc["filename"],
                                "page_number": p["page_number"],
                                "label": p["label"],
                                "score": 1.0,
                                "text": p["text"],
                                "excerpt": p["text"][:220].replace("\n", " ").strip(),
                            }
                        )

    # Collect raw base64 images for Ollama plus preview data URLs for persistence
    raw_images: list[str] = []
    stored_images: list[str] = []
    for img in req.images:
        data_url = str(img.get("data_url") or "")
        b64 = str(img.get("base64") or _strip_data_url_prefix(data_url))
        if b64:
            raw_images.append(b64)
            stored_images.append(data_url if data_url.startswith("data:") else f"data:image/jpeg;base64,{b64}")

    # Persist user message immediately
    attachments_meta = [
        {"id": d["id"], "filename": d["filename"], "page_count": d["page_count"], "file_type": d["file_type"]}
        for d in attached_docs
    ]
    existing_msgs = db.get_messages(conv_id)
    if not existing_msgs:
        new_title = _auto_title(req.message, [d["filename"] for d in attached_docs], len(raw_images))
        db.update_conversation(conv_id, title=new_title, model=req.model)
    else:
        db.update_conversation(conv_id, model=req.model)

    db.add_message(
        conv_id,
        "user",
        req.message,
        images=stored_images,
        attachments=attachments_meta,
    )

    # Keep only recent conversation turns to stay well inside num_ctx=4096
    history_window = existing_msgs[-8:]
    system_prompt = _build_system_prompt(attached_docs, rag_hits, req.use_tools)
    ollama_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for m in history_window:
        msg_obj: dict[str, Any] = {"role": m["role"], "content": m["content"]}
        # Do not replay old heavy base64 images from older turns unless needed
        ollama_messages.append(msg_obj)

    current_user_msg: dict[str, Any] = {"role": "user", "content": req.message or "Please analyze the attached file(s)."}
    if raw_images:
        current_user_msg["images"] = raw_images
    ollama_messages.append(current_user_msg)

    async def event_generator():
        yield _sse("meta", {"conversation_id": conv_id, "title": db.get_conversation(conv_id)["title"]})

        full_content = ""
        full_thinking = ""
        tool_events: list[dict[str, Any]] = []
        collected_citations: list[dict[str, Any]] = [
            {
                "doc_id": h["doc_id"],
                "filename": h["filename"],
                "page_number": h["page_number"],
                "label": h["label"],
                "excerpt": h["excerpt"],
            }
            for h in rag_hits
        ]
        collected_extractions: list[dict[str, Any]] = []

        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                caps = await _get_model_capabilities(client, req.model)
                allow_tools = req.use_tools and (not caps or "tools" in caps)
                allow_think_param = not caps or "thinking" in caps or "qwen3" in req.model.lower() or "gemma4" in req.model.lower()

                if raw_images and caps and "vision" not in caps:
                    yield _sse(
                        "warning",
                        {"message": f"Model '{req.model}' does not advertise vision support; switch to qwen3.5:2b or qwen3.5:0.8b for images."},
                    )

                for _round in range(MAX_TOOL_ROUNDS):
                    payload: dict[str, Any] = {
                        "model": req.model,
                        "messages": ollama_messages,
                        "keep_alive": req.keep_alive,
                        "stream": True,
                        "options": {
                            "num_ctx": req.num_ctx,
                            "temperature": 0.3,
                        },
                    }
                    if allow_think_param:
                        payload["think"] = req.think
                    if allow_tools:
                        payload["tools"] = tools.TOOL_DEFINITIONS

                    round_content = ""
                    round_thinking = ""
                    round_tool_calls: list[dict[str, Any]] = []

                    async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as resp:
                        if resp.status_code != 200:
                            err_body = (await resp.aread()).decode("utf-8", errors="replace")
                            # Graceful fallback if a model rejects tools or think parameter
                            if resp.status_code == 400 and "does not support tools" in err_body and allow_tools:
                                allow_tools = False
                                payload.pop("tools", None)
                                async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as retry_resp:
                                    if retry_resp.status_code != 200:
                                        retry_err = (await retry_resp.aread()).decode("utf-8", errors="replace")
                                        raise RuntimeError(f"Ollama error {retry_resp.status_code}: {retry_err}")
                                    async for line in retry_resp.aiter_lines():
                                        if not line.strip():
                                            continue
                                        chunk = json.loads(line)
                                        msg = chunk.get("message") or {}
                                        if msg.get("thinking"):
                                            round_thinking += msg["thinking"]
                                            full_thinking += msg["thinking"]
                                            yield _sse("thinking", {"delta": msg["thinking"]})
                                        if msg.get("content"):
                                            round_content += msg["content"]
                                            full_content += msg["content"]
                                            yield _sse("token", {"delta": msg["content"]})
                            elif resp.status_code == 400 and "does not support thinking" in err_body and allow_think_param:
                                allow_think_param = False
                                payload.pop("think", None)
                                async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/chat", json=payload) as retry_resp:
                                    if retry_resp.status_code != 200:
                                        retry_err = (await retry_resp.aread()).decode("utf-8", errors="replace")
                                        raise RuntimeError(f"Ollama error {retry_resp.status_code}: {retry_err}")
                                    async for line in retry_resp.aiter_lines():
                                        if not line.strip():
                                            continue
                                        chunk = json.loads(line)
                                        msg = chunk.get("message") or {}
                                        if msg.get("content"):
                                            round_content += msg["content"]
                                            full_content += msg["content"]
                                            yield _sse("token", {"delta": msg["content"]})
                            else:
                                raise RuntimeError(f"Ollama error {resp.status_code}: {err_body}")
                        else:
                            async for line in resp.aiter_lines():
                                if not line.strip():
                                    continue
                                chunk = json.loads(line)
                                msg = chunk.get("message") or {}
                                if msg.get("thinking"):
                                    round_thinking += msg["thinking"]
                                    full_thinking += msg["thinking"]
                                    yield _sse("thinking", {"delta": msg["thinking"]})
                                if msg.get("content"):
                                    round_content += msg["content"]
                                    full_content += msg["content"]
                                    yield _sse("token", {"delta": msg["content"]})
                                if msg.get("tool_calls"):
                                    round_tool_calls.extend(msg["tool_calls"])

                    if not round_tool_calls:
                        break

                    ollama_messages.append(
                        {
                            "role": "assistant",
                            "content": round_content,
                            "tool_calls": round_tool_calls,
                        }
                    )

                    for tc in round_tool_calls:
                        fn = tc.get("function") or {}
                        tool_name = str(fn.get("name") or "")
                        tool_args = fn.get("arguments") or {}
                        yield _sse("tool_start", {"name": tool_name, "arguments": tool_args})

                        result_text, side_effects = await tools.execute_tool(
                            tool_name,
                            tool_args,
                            active_doc_ids=[d["id"] for d in attached_docs] or None,
                        )
                        collected_citations.extend(side_effects.get("citations") or [])
                        for ext_item in side_effects.get("extractions") or []:
                            collected_extractions.append(ext_item)
                            yield _sse("extraction", {"extraction": ext_item})

                        event_rec = {
                            "name": tool_name,
                            "arguments": tool_args,
                            "preview": result_text[:300],
                        }
                        tool_events.append(event_rec)
                        yield _sse("tool_end", event_rec)

                        ollama_messages.append(
                            {
                                "role": "tool",
                                "tool_name": tool_name,
                                "content": result_text,
                            }
                        )

        except httpx.ConnectError:
            err_text = "Ollama is offline. Start Ollama (`ollama serve` or click **Start Ollama**) and try again."
            full_content = err_text
            yield _sse("error", {"message": err_text})
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            err_text = f"Error talking to Ollama: {err_detail}"
            full_content = full_content or err_text
            yield _sse("error", {"message": err_text})

        # Deduplicate citations cleanly while preserving order
        dedup_citations: list[dict[str, Any]] = []
        seen_cites: set[tuple[str, int]] = set()
        for c in collected_citations:
            key = (str(c.get("doc_id", "")), int(c.get("page_number", 0)))
            if key not in seen_cites:
                seen_cites.add(key)
                dedup_citations.append(c)

        saved_msg = db.add_message(
            conv_id,
            "assistant",
            full_content,
            thinking=full_thinking,
            tool_events=tool_events,
            citations=dedup_citations,
            extractions=collected_extractions,
        )
        yield _sse(
            "done",
            {
                "message": saved_msg,
                "citations": dedup_citations,
                "extractions": collected_extractions,
            },
        )

    return StreamingResponse(event_generator(), media_type="text/event-stream")
