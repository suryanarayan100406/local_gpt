"""Automated tests for extractors, tools, RAG, database persistence, and FastAPI routes."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import fitz
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from openpyxl import Workbook
from PIL import Image

import app as web_app
import db
import extractors
import rag
import tools


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    test_db = tmp_path / "test_chat.db"
    scanned = tmp_path / "scanned"
    scanned.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(db, "DB_PATH", test_db)
    monkeypatch.setattr(web_app, "SCANNED_DIR", scanned)
    db.init_db(test_db)
    return test_db


def _make_sample_png(width: int = 1600, height: int = 900) -> bytes:
    img = Image.new("RGB", (width, height), color=(24, 110, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_sample_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    return doc.tobytes()


def _make_sample_docx(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_paragraph(text)
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Item"
    tbl.cell(0, 1).text = "Cost"
    tbl.cell(1, 0).text = "Resistor"
    tbl.cell(1, 1).text = "12.50"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_sample_xlsx() -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "LabData"
    ws.append(["Sample", "Voltage_V"])
    ws.append(["S1", 3.3])
    ws.append(["S2", 5.0])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_image_resize_and_base64() -> None:
    raw = _make_sample_png(2000, 1000)
    res = extractors.process_image_bytes(raw, max_side=1024)
    assert res["width"] == 1024
    assert res["height"] == 512
    assert res["data_url"].startswith("data:image/jpeg;base64,")
    assert len(res["base64"]) > 100


def test_extractors_pdf_docx_xlsx_csv_matlab() -> None:
    pdf_info = extractors.extract_document("report.pdf", _make_sample_pdf("Hello MATLAB Signal Lab Page 1 " * 3))
    assert pdf_info["file_type"] == "pdf"
    assert pdf_info["pages"][0]["page_number"] == 1
    assert "MATLAB Signal Lab" in pdf_info["pages"][0]["text"]

    docx_info = extractors.extract_document("notes.docx", _make_sample_docx("Experimental Setup Notes"))
    assert "Experimental Setup Notes" in docx_info["pages"][0]["text"]
    assert "Resistor | 12.50" in docx_info["pages"][0]["text"]

    xlsx_info = extractors.extract_document("data.xlsx", _make_sample_xlsx())
    assert xlsx_info["pages"][0]["label"] == "Sheet: LabData"
    assert "Voltage_V" in xlsx_info["pages"][0]["text"]

    csv_info = extractors.extract_document("vals.csv", b"a,b\n1,2\n3,4\n")
    assert "a | b" in csv_info["pages"][0]["text"]

    m_info = extractors.extract_document("filter_demo.m", b"fs = 1000;\nt = 0:1/fs:1;\ny = sin(2*pi*50*t);\n")
    assert "fs = 1000;" in m_info["pages"][0]["text"]


def test_safe_calculator_and_blocks_unsafe() -> None:
    assert tools.safe_eval_math("sqrt(3**2 + 4**2)") == pytest.approx(5.0)
    assert tools.safe_eval_math("round(sin(pi / 2), 4)") == 1.0
    with pytest.raises(ValueError):
        tools.safe_eval_math("__import__('os').system('echo hi')")


def test_tools_and_keyword_rag_fallback(temp_db: Path) -> None:
    async def _run() -> None:
        doc_id = "doc-1"
        pages = [
            {"page_number": 1, "label": "Page 1", "text": "Butterworth lowpass filter cutoff frequency is 120 Hz.", "is_scanned": False},
            {"page_number": 2, "label": "Page 2", "text": "Invoice Total: 450 USD for MATLAB toolbox sensor kit.", "is_scanned": False},
        ]
        chunks = rag.chunk_pages(pages)
        db.save_document(
            doc_id=doc_id,
            filename="lab_spec.pdf",
            file_type="pdf",
            size_bytes=512,
            summary="Lab spec",
            pages=pages,
            chunks=chunks,
            indexed_embeddings=False,
            db_path=temp_db,
        )

        list_out, _ = await tools.execute_tool("list_uploaded_documents", {})
        assert "lab_spec.pdf" in list_out

        page_out, page_fx = await tools.execute_tool("read_document_page", {"doc_id": doc_id, "page_number": 2})
        assert "450 USD" in page_out
        assert page_fx["citations"][0]["page_number"] == 2

        search_out, search_fx = await tools.execute_tool("search_documents", {"query": "Butterworth cutoff 120 Hz"})
        assert "Butterworth" in search_out
        assert search_fx["citations"][0]["page_number"] == 1

        ext_out, ext_fx = await tools.execute_tool(
            "extract_structured_json",
            {
                "title": "Invoice Items",
                "fields": ["item", "amount"],
                "records": [{"item": "Sensor Kit", "amount": 450}],
            },
        )
        assert json.loads(ext_out)["row_count"] == 1
        assert "Sensor Kit,450" in ext_fx["extractions"][0]["csv"]

    asyncio.run(_run())


def test_fastapi_routes_upload_and_crud(temp_db: Path) -> None:
    with TestClient(web_app.app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 200

        # Upload image
        png = _make_sample_png(1400, 700)
        img_resp = client.post("/api/upload/image", files={"file": ("plot.png", png, "image/png")})
        assert img_resp.status_code == 200
        assert img_resp.json()["width"] == 1024

        # Upload document (embed=false to test pure route cleanly without requiring Ollama)
        pdf = _make_sample_pdf("Torque sensor calibration table page 1 " * 3)
        doc_resp = client.post(
            "/api/upload/document",
            files={"file": ("calib.pdf", pdf, "application/pdf")},
            data={"embed": "false"},
        )
        assert doc_resp.status_code == 200
        doc_id = doc_resp.json()["id"]

        docs_list = client.get("/api/documents").json()
        assert len(docs_list) == 1
        assert docs_list[0]["filename"] == "calib.pdf"

        conv = client.post("/api/conversations", json={"title": "Test Chat", "model": "qwen3.5:2b"}).json()
        assert client.get(f"/api/conversations/{conv['id']}").status_code == 200
        assert client.delete(f"/api/documents/{doc_id}").json()["deleted"] is True
        assert client.delete(f"/api/conversations/{conv['id']}").json()["deleted"] is True
