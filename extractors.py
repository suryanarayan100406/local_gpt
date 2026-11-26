"""Lightweight document and image extraction utilities (CPU-only, low RAM)."""

from __future__ import annotations

import base64
import csv
import io
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from openpyxl import load_workbook
from PIL import Image, ImageOps

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".m",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".css",
    ".sql",
    ".tex",
    ".log",
    ".ini",
    ".cfg",
    ".sh",
    ".bat",
    ".ps1",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
SUPPORTED_DOC_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv"} | TEXT_EXTENSIONS


def process_image_bytes(raw_bytes: bytes, max_side: int = 1024) -> dict[str, Any]:
    """Normalize orientation, resize to cap vision RAM/tokens, and return raw base64 + data URL."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        width, height = img.size
        if max(width, height) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            width, height = img.size

        out = io.BytesIO()
        # JPEG quality 88 keeps text crisp while shrinking payload size dramatically
        img_format = "PNG" if img.mode == "L" else "JPEG"
        mime = "image/png" if img_format == "PNG" else "image/jpeg"
        save_kwargs: dict[str, Any] = {"optimize": True}
        if img_format == "JPEG":
            save_kwargs["quality"] = 88
        img.save(out, format=img_format, **save_kwargs)
        encoded = base64.b64encode(out.getvalue()).decode("ascii")

    return {
        "base64": encoded,
        "data_url": f"data:{mime};base64,{encoded}",
        "mime": mime,
        "width": width,
        "height": height,
    }


def _split_text_to_pages(text: str, page_chars: int = 3500, label_prefix: str = "Section") -> list[dict[str, Any]]:
    """Split long plain-text documents into logical pages cleanly on line boundaries."""
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return [{"page_number": 1, "label": f"{label_prefix} 1", "text": "", "is_scanned": False}]

    lines = cleaned.split("\n")
    pages: list[dict[str, Any]] = []
    current_lines: list[str] = []
    current_len = 0

    for line in lines:
        if current_len + len(line) + 1 > page_chars and current_lines:
            page_num = len(pages) + 1
            pages.append(
                {
                    "page_number": page_num,
                    "label": f"{label_prefix} {page_num}",
                    "text": "\n".join(current_lines).strip(),
                    "is_scanned": False,
                }
            )
            current_lines = []
            current_len = 0
        current_lines.append(line)
        current_len += len(line) + 1

    if current_lines:
        page_num = len(pages) + 1
        pages.append(
            {
                "page_number": page_num,
                "label": f"{label_prefix} {page_num}",
                "text": "\n".join(current_lines).strip(),
                "is_scanned": False,
            }
        )
    return pages


def _extract_pdf(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Extract text page-by-page from a PDF and flag low-text scanned pages."""
    pages: list[dict[str, Any]] = []
    with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            is_scanned = len(text) < 40
            if is_scanned and not text:
                text = "[Scanned or image-only PDF page — low selectable text]"
            pages.append(
                {
                    "page_number": idx,
                    "label": f"Page {idx}",
                    "text": text,
                    "is_scanned": is_scanned,
                }
            )
    return pages or [{"page_number": 1, "label": "Page 1", "text": "", "is_scanned": True}]


def render_pdf_scanned_pages(raw_bytes: bytes, max_pages: int = 3, dpi: int = 150) -> list[dict[str, Any]]:
    """Render scanned PDF pages to resized base64 PNG/JPEG for vision OCR fallback."""
    rendered: list[dict[str, Any]] = []
    with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
        for idx, page in enumerate(doc, start=1):
            if len(rendered) >= max_pages:
                break
            if len(page.get_text("text").strip()) >= 40:
                continue
            pix = page.get_pixmap(dpi=dpi)
            img_info = process_image_bytes(pix.tobytes("png"), max_side=1024)
            rendered.append({"page_number": idx, **img_info})
    return rendered


def _extract_docx(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Extract paragraphs and Markdown-formatted tables from a DOCX file."""
    doc = DocxDocument(io.BytesIO(raw_bytes))
    blocks: list[str] = []

    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            blocks.append(txt)

    for table in doc.tables:
        table_lines: list[str] = []
        for row_idx, row in enumerate(table.rows):
            cells = [c.text.replace("\n", " ").strip() for c in row.cells]
            table_lines.append(" | ".join(cells))
            if row_idx == 0:
                table_lines.append(" | ".join("---" for _ in cells))
        if table_lines:
            blocks.append("\n".join(table_lines))

    return _split_text_to_pages("\n\n".join(blocks), label_prefix="Section")


def _extract_xlsx(raw_bytes: bytes, max_rows_per_sheet: int = 500) -> list[dict[str, Any]]:
    """Extract worksheet tables from an Excel workbook into per-sheet pages."""
    wb = load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
    pages: list[dict[str, Any]] = []
    try:
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            lines: list[str] = []
            row_count = 0
            truncated = False
            for row in ws.iter_rows(values_only=True):
                if all(cell is None or str(cell).strip() == "" for cell in row):
                    continue
                row_count += 1
                if row_count > max_rows_per_sheet:
                    truncated = True
                    break
                cells = ["" if c is None else str(c).strip() for c in row]
                lines.append(" | ".join(cells))
            if truncated:
                lines.append(f"... [Truncated after {max_rows_per_sheet} rows for low-memory mode]")
            pages.append(
                {
                    "page_number": idx,
                    "label": f"Sheet: {sheet_name}",
                    "text": "\n".join(lines).strip(),
                    "is_scanned": False,
                }
            )
    finally:
        wb.close()
    return pages or [{"page_number": 1, "label": "Sheet 1", "text": "", "is_scanned": False}]


def _extract_csv(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Extract CSV rows cleanly and format with headers preserved per page."""
    text = _decode_text(raw_bytes)
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return [{"page_number": 1, "label": "Rows 1", "text": "", "is_scanned": False}]

    header = " | ".join(c.strip() for c in rows[0])
    body_lines = [" | ".join(c.strip() for c in r) for r in rows[1:]]
    full_text = header if not body_lines else f"{header}\n" + "\n".join(body_lines)
    return _split_text_to_pages(full_text, page_chars=3800, label_prefix="Slice")


def _decode_text(raw_bytes: bytes) -> str:
    """Decode text safely using UTF-8 with Latin-1 fallback."""
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1", errors="replace")


def extract_document(filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Extract structured page records and a compact summary from an uploaded document."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_DOC_EXTENSIONS:
        raise ValueError(
            f"Unsupported document extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_DOC_EXTENSIONS))}"
        )

    if ext == ".pdf":
        pages = _extract_pdf(raw_bytes)
    elif ext == ".docx":
        pages = _extract_docx(raw_bytes)
    elif ext == ".xlsx":
        pages = _extract_xlsx(raw_bytes)
    elif ext == ".csv":
        pages = _extract_csv(raw_bytes)
    else:
        pages = _split_text_to_pages(_decode_text(raw_bytes), label_prefix="Section")

    preview_snippet = ""
    for p in pages:
        if p["text"] and not p["text"].startswith("[Scanned"):
            preview_snippet = p["text"][:320].replace("\n", " ").strip()
            break
    if not preview_snippet:
        preview_snippet = pages[0]["text"][:200] if pages else "Empty document"

    summary = f"{filename} ({ext}, {len(pages)} page(s)/section(s)) — {preview_snippet}"
    return {
        "filename": filename,
        "file_type": ext.lstrip(".") or "txt",
        "size_bytes": len(raw_bytes),
        "pages": pages,
        "summary": summary,
    }
