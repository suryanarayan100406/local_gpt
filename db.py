"""SQLite storage for conversations, messages, documents, and RAG chunks."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "chat.db"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection configured with WAL mode and foreign keys."""
    resolved_path = db_path or DB_PATH
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create database tables if they do not already exist."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                thinking TEXT DEFAULT '',
                images_json TEXT DEFAULT '[]',
                attachments_json TEXT DEFAULT '[]',
                tool_events_json TEXT DEFAULT '[]',
                citations_json TEXT DEFAULT '[]',
                extractions_json TEXT DEFAULT '[]',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                summary TEXT NOT NULL,
                indexed_embeddings INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page_number INTEGER NOT NULL,
                label TEXT NOT NULL,
                text TEXT NOT NULL,
                is_scanned INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page_number INTEGER NOT NULL,
                label TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_pages_doc ON document_pages(doc_id, page_number);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks(doc_id, chunk_index);
            """
        )


def create_conversation(
    title: str = "New chat",
    model: str = "qwen3.5:2b",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create and persist a new conversation."""
    conv_id = str(uuid.uuid4())
    now = utc_now_iso()
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO conversations (id, title, model, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (conv_id, title, model, now, now),
        )
    return {"id": conv_id, "title": title, "model": model, "created_at": now, "updated_at": now}


def list_conversations(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all conversations ordered from most recently updated."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, model, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conv_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single conversation by ID."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT id, title, model, created_at, updated_at FROM conversations WHERE id = ?",
            (conv_id,),
        ).fetchone()
    return dict(row) if row else None


def update_conversation(
    conv_id: str,
    title: str | None = None,
    model: str | None = None,
    db_path: Path | None = None,
) -> None:
    """Update conversation title, model, and updated_at timestamp."""
    now = utc_now_iso()
    with get_conn(db_path) as conn:
        if title is not None and model is not None:
            conn.execute(
                "UPDATE conversations SET title = ?, model = ?, updated_at = ? WHERE id = ?",
                (title, model, now, conv_id),
            )
        elif title is not None:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, conv_id),
            )
        elif model is not None:
            conn.execute(
                "UPDATE conversations SET model = ?, updated_at = ? WHERE id = ?",
                (model, now, conv_id),
            )
        else:
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conv_id),
            )


def delete_conversation(conv_id: str, db_path: Path | None = None) -> bool:
    """Delete a conversation and its messages."""
    with get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    return cur.rowcount > 0


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    *,
    thinking: str = "",
    images: list[str] | None = None,
    attachments: list[dict[str, Any]] | None = None,
    tool_events: list[dict[str, Any]] | None = None,
    citations: list[dict[str, Any]] | None = None,
    extractions: list[dict[str, Any]] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Append a message to a conversation and bump updated_at."""
    now = utc_now_iso()
    images_json = json.dumps(images or [])
    attachments_json = json.dumps(attachments or [])
    tool_events_json = json.dumps(tool_events or [])
    citations_json = json.dumps(citations or [])
    extractions_json = json.dumps(extractions or [])
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO messages (
                conversation_id, role, content, thinking, images_json,
                attachments_json, tool_events_json, citations_json, extractions_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content,
                thinking,
                images_json,
                attachments_json,
                tool_events_json,
                citations_json,
                extractions_json,
                now,
            ),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        msg_id = cur.lastrowid
    return {
        "id": msg_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "thinking": thinking,
        "images": images or [],
        "attachments": attachments or [],
        "tool_events": tool_events or [],
        "citations": citations or [],
        "extractions": extractions or [],
        "created_at": now,
    }


def get_messages(conversation_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return ordered messages for a conversation with JSON fields decoded."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, conversation_id, role, content, thinking, images_json,
                   attachments_json, tool_events_json, citations_json, extractions_json, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
    result: list[dict[str, Any]] = []
    for r in rows:
        result.append(
            {
                "id": r["id"],
                "conversation_id": r["conversation_id"],
                "role": r["role"],
                "content": r["content"],
                "thinking": r["thinking"] or "",
                "images": json.loads(r["images_json"] or "[]"),
                "attachments": json.loads(r["attachments_json"] or "[]"),
                "tool_events": json.loads(r["tool_events_json"] or "[]"),
                "citations": json.loads(r["citations_json"] or "[]"),
                "extractions": json.loads(r["extractions_json"] or "[]"),
                "created_at": r["created_at"],
            }
        )
    return result


def save_document(
    *,
    doc_id: str,
    filename: str,
    file_type: str,
    size_bytes: int,
    summary: str,
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    indexed_embeddings: bool,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Persist an extracted document, its pages, and its RAG chunks."""
    now = utc_now_iso()
    char_count = sum(len(p["text"]) for p in pages)
    page_count = len(pages)
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, filename, file_type, size_bytes, page_count,
                char_count, summary, indexed_embeddings, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                filename,
                file_type,
                size_bytes,
                page_count,
                char_count,
                summary,
                1 if indexed_embeddings else 0,
                now,
            ),
        )
        conn.executemany(
            """
            INSERT INTO document_pages (doc_id, page_number, label, text, is_scanned)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (doc_id, p["page_number"], p["label"], p["text"], 1 if p.get("is_scanned") else 0)
                for p in pages
            ],
        )
        conn.executemany(
            """
            INSERT INTO document_chunks (doc_id, page_number, label, chunk_index, text, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    doc_id,
                    c["page_number"],
                    c["label"],
                    c["chunk_index"],
                    c["text"],
                    c.get("embedding"),
                )
                for c in chunks
            ],
        )
    return {
        "id": doc_id,
        "filename": filename,
        "file_type": file_type,
        "size_bytes": size_bytes,
        "page_count": page_count,
        "char_count": char_count,
        "summary": summary,
        "indexed_embeddings": bool(indexed_embeddings),
        "chunk_count": len(chunks),
        "created_at": now,
    }


def list_documents(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return metadata for all uploaded documents."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, file_type, size_bytes, page_count,
                   char_count, summary, indexed_embeddings, created_at
            FROM documents
            ORDER BY created_at DESC
            """
        ).fetchall()
    return [
        {**dict(r), "indexed_embeddings": bool(r["indexed_embeddings"])}
        for r in rows
    ]


def get_document(doc_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return document metadata by ID."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, filename, file_type, size_bytes, page_count,
                   char_count, summary, indexed_embeddings, created_at
            FROM documents WHERE id = ?
            """,
            (doc_id,),
        ).fetchone()
    if not row:
        return None
    return {**dict(row), "indexed_embeddings": bool(row["indexed_embeddings"])}


def get_document_pages(doc_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all pages for a document ordered by page number."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT page_number, label, text, is_scanned
            FROM document_pages
            WHERE doc_id = ?
            ORDER BY page_number ASC
            """,
            (doc_id,),
        ).fetchall()
    return [{**dict(r), "is_scanned": bool(r["is_scanned"])} for r in rows]


def get_document_page(
    doc_id: str,
    page_number: int,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return a single page from an uploaded document."""
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT d.filename, p.doc_id, p.page_number, p.label, p.text, p.is_scanned
            FROM document_pages p
            JOIN documents d ON d.id = p.doc_id
            WHERE p.doc_id = ? AND p.page_number = ?
            """,
            (doc_id, page_number),
        ).fetchone()
    return dict(row) if row else None


def get_chunks(doc_ids: list[str] | None = None, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return RAG chunks joined with document filename, optionally filtered by doc IDs."""
    with get_conn(db_path) as conn:
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            rows = conn.execute(
                f"""
                SELECT c.id, c.doc_id, d.filename, c.page_number, c.label, c.chunk_index, c.text, c.embedding
                FROM document_chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.doc_id IN ({placeholders})
                ORDER BY c.id ASC
                """,
                doc_ids,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT c.id, c.doc_id, d.filename, c.page_number, c.label, c.chunk_index, c.text, c.embedding
                FROM document_chunks c
                JOIN documents d ON d.id = c.doc_id
                ORDER BY c.id ASC
                """
            ).fetchall()
    return [dict(r) for r in rows]


def delete_document(doc_id: str, db_path: Path | None = None) -> bool:
    """Delete a document and cascade to its pages and chunks."""
    with get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return cur.rowcount > 0
