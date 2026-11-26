"""Live end-to-end verification against running FastAPI app and local Ollama."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import fitz
import httpx
from PIL import Image, ImageDraw

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def make_ocr_png() -> bytes:
    img = Image.new("RGB", (640, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((30, 60), "MATLAB GAIN = 42.5", fill=(0, 0, 0))
    draw.text((30, 110), "SENSOR_ID: TX-908", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_test_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Project Orion MATLAB Notes\nSampling rate fs = 2500 Hz.\nCutoff frequency fc = 180 Hz.\n",
    )
    return doc.tobytes()


def stream_chat(client: httpx.Client, payload: dict) -> dict:
    tokens: list[str] = []
    tools_used: list[str] = []
    citations: list[dict] = []
    extractions: list[dict] = []
    errors: list[str] = []
    conv_id = payload.get("conversation_id")

    with client.stream("POST", f"{BASE_URL}/api/chat", json=payload, timeout=180.0) as resp:
        assert resp.status_code == 200, f"HTTP {resp.status_code}"
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            evt = json.loads(line[6:])
            etype = evt.get("type")
            if etype == "meta":
                conv_id = evt.get("conversation_id")
            elif etype == "token":
                tokens.append(evt.get("delta", ""))
            elif etype == "tool_end":
                tools_used.append(evt.get("name", ""))
            elif etype == "extraction":
                extractions.append(evt.get("extraction", {}))
            elif etype == "error":
                errors.append(evt.get("message", ""))
            elif etype == "done":
                citations = evt.get("citations", [])

    return {
        "conversation_id": conv_id,
        "text": "".join(tokens).strip(),
        "tools": tools_used,
        "citations": citations,
        "extractions": extractions,
        "errors": errors,
    }


def main() -> None:
    with httpx.Client(timeout=60.0) as client:
        status = client.get(f"{BASE_URL}/api/status").json()
        print("STATUS:", json.dumps({
            "ollama_online": status["ollama_online"],
            "models": [m["name"] for m in status["installed_models"]],
        }))
        assert status["ollama_online"], "Ollama must be running for live_e2e.py"
        installed = {m["name"] for m in status["installed_models"]}
        assert "qwen3.5:0.8b" in installed
        assert "qwen3.5:2b" in installed

        # 1. Upload image + test OCR with qwen3.5:2b
        img_res = client.post(
            f"{BASE_URL}/api/upload/image",
            files={"file": ("ocr_test.png", make_ocr_png(), "image/png")},
        )
        assert img_res.status_code == 200
        img_obj = img_res.json()

        r_vision = stream_chat(
            client,
            {
                "model": "qwen3.5:2b",
                "message": "Read the exact text in this image.",
                "think": False,
                "use_tools": False,
                "use_rag": False,
                "images": [img_obj],
            },
        )
        print("VISION 2B:", r_vision["text"])
        assert not r_vision["errors"], r_vision["errors"]
        assert "42.5" in r_vision["text"] or "TX-908" in r_vision["text"]

        # 2. Upload PDF with embeddings (all-minilm) + test RAG citation & qwen3.5:0.8b
        pdf_res = client.post(
            f"{BASE_URL}/api/upload/document",
            files={"file": ("orion_notes.pdf", make_test_pdf(), "application/pdf")},
            data={"embed": "true"},
        )
        assert pdf_res.status_code == 200
        doc = pdf_res.json()
        print("UPLOADED DOC:", doc["filename"], "indexed_embeddings=", doc["indexed_embeddings"])

        r_rag = stream_chat(
            client,
            {
                "model": "qwen3.5:0.8b",
                "message": "What is the sampling rate fs in orion_notes.pdf?",
                "think": False,
                "use_tools": True,
                "use_rag": True,
                "doc_ids": [doc["id"]],
            },
        )
        print("RAG 0.8B:", r_rag["text"], "| citations:", len(r_rag["citations"]))
        assert not r_rag["errors"], r_rag["errors"]
        assert "2500" in r_rag["text"]
        assert len(r_rag["citations"]) >= 1

        # 3. Test tool calling (safe_calculator + extract_structured_json) with qwen3.5:2b
        r_tool = stream_chat(
            client,
            {
                "model": "qwen3.5:2b",
                "message": "Use safe_calculator to compute sqrt(144) + 25 and tell me the result.",
                "think": False,
                "use_tools": True,
                "use_rag": False,
            },
        )
        print("TOOL 2B:", r_tool["text"], "| tools:", r_tool["tools"])
        assert not r_tool["errors"], r_tool["errors"]
        assert "37" in r_tool["text"]

        # 4. Direct JSON extraction endpoint test
        ext_res = client.post(
            f"{BASE_URL}/api/extract",
            files={"file": ("ocr_test.png", make_ocr_png(), "image/png")},
            data={"schema_hint": "gain and sensor_id", "model": "qwen3.5:2b"},
            timeout=120.0,
        )
        assert ext_res.status_code == 200
        print("DIRECT EXTRACT:", json.dumps(ext_res.json()))

        # 5. Cleanup test doc + test conv + unload model RAM
        client.delete(f"{BASE_URL}/api/documents/{doc['id']}")
        for cid in [r_vision["conversation_id"], r_rag["conversation_id"], r_tool["conversation_id"]]:
            if cid:
                client.delete(f"{BASE_URL}/api/conversations/{cid}")

        unload = client.post(f"{BASE_URL}/api/ollama/unload").json()
        print("UNLOADED:", unload)

        status_after = client.get(f"{BASE_URL}/api/status").json()
        print("LOADED AFTER UNLOAD:", status_after["loaded_models"])
        assert len(status_after["loaded_models"]) == 0
        print("ALL LIVE E2E CHECKS PASSED!")


if __name__ == "__main__":
    main()
