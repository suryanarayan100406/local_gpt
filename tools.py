"""Ollama tool-calling schemas and safe local tool execution handlers."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import operator
from typing import Any

import db
import rag

_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pow": pow,
    "factorial": math.factorial,
    "degrees": math.degrees,
    "radians": math.radians,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def safe_eval_math(expression: str) -> float | int:
    """Safely evaluate arithmetic and math expressions via AST without eval()."""
    tree = ast.parse(expression.strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"Unknown symbol: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = _SAFE_FUNCS.get(node.func.id)
            if func is None:
                raise ValueError(f"Disallowed function: {node.func.id}")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported")
            args = [_eval(a) for a in node.args]
            return func(*args)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(elt) for elt in node.elts]
        raise ValueError(f"Unsupported syntax node: {type(node).__name__}")

    return _eval(tree)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_uploaded_documents",
            "description": "List all uploaded documents in the workspace with their doc_id, filename, page_count, and summary.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document_page",
            "description": "Read a specific page or sheet from an uploaded document by doc_id and 1-based page_number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Document ID from list_uploaded_documents or attachment header"},
                    "page_number": {"type": "integer", "description": "1-based page or sheet number"},
                },
                "required": ["doc_id", "page_number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search uploaded documents using semantic and keyword RAG search to find relevant passages with page citations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or keywords"},
                    "top_k": {"type": "integer", "description": "Number of top passages to return (1-8)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_structured_json",
            "description": "Save structured rows or key-value fields extracted from a document or image so the user can download them as JSON or CSV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short title for the extracted dataset"},
                    "fields": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Column or field names",
                    },
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of extracted JSON objects matching fields",
                    },
                },
                "required": ["title", "records"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "safe_calculator",
            "description": "Evaluate exact arithmetic or scientific math expressions (supports +, -, *, /, **, sqrt, sin, cos, tan, log, exp, pi, e).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression such as 'sqrt(3**2 + 4**2)'"},
                },
                "required": ["expression"],
            },
        },
    },
]


def _records_to_csv(fields: list[str], records: list[dict[str, Any]]) -> str:
    """Convert structured extraction records into a clean CSV string."""
    if not fields and records:
        seen: list[str] = []
        for rec in records:
            for k in rec.keys():
                if k not in seen:
                    seen.append(str(k))
        fields = seen
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        writer.writerow({k: rec.get(k, "") for k in fields})
    return buf.getvalue()


async def execute_tool(
    name: str,
    arguments: dict[str, Any] | str,
    *,
    active_doc_ids: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Execute a declared tool safely and return (result_text, ui_side_effects)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = {}

    side_effects: dict[str, Any] = {"citations": [], "extractions": []}

    if name == "list_uploaded_documents":
        docs = db.list_documents()
        compact = [
            {
                "doc_id": d["id"],
                "filename": d["filename"],
                "file_type": d["file_type"],
                "page_count": d["page_count"],
                "summary": d["summary"],
            }
            for d in docs
        ]
        return json.dumps({"documents": compact}, ensure_ascii=False), side_effects

    if name == "read_document_page":
        doc_id = str(arguments.get("doc_id", "")).strip()
        try:
            page_num = int(arguments.get("page_number", 1))
        except (TypeError, ValueError):
            page_num = 1
        page = db.get_document_page(doc_id, page_num)
        if not page:
            return json.dumps({"error": f"Page {page_num} not found for doc_id '{doc_id}'"}), side_effects
        side_effects["citations"].append(
            {
                "doc_id": page["doc_id"],
                "filename": page["filename"],
                "page_number": page["page_number"],
                "label": page["label"],
                "excerpt": page["text"][:220].replace("\n", " ").strip(),
            }
        )
        return json.dumps(
            {
                "doc_id": page["doc_id"],
                "filename": page["filename"],
                "page_number": page["page_number"],
                "label": page["label"],
                "text": page["text"][:6000],
            },
            ensure_ascii=False,
        ), side_effects

    if name == "search_documents":
        query = str(arguments.get("query", "")).strip()
        try:
            top_k = max(1, min(8, int(arguments.get("top_k", 4))))
        except (TypeError, ValueError):
            top_k = 4
        hits = await rag.retrieve_relevant_chunks(
            query,
            doc_ids=active_doc_ids or None,
            top_k=top_k,
        )
        side_effects["citations"].extend(
            [
                {
                    "doc_id": h["doc_id"],
                    "filename": h["filename"],
                    "page_number": h["page_number"],
                    "label": h["label"],
                    "excerpt": h["excerpt"],
                }
                for h in hits
            ]
        )
        return json.dumps({"matches": hits}, ensure_ascii=False), side_effects

    if name == "extract_structured_json":
        title = str(arguments.get("title") or "Extracted Data").strip()
        raw_records = arguments.get("records")
        if not isinstance(raw_records, list):
            raw_records = [raw_records] if isinstance(raw_records, dict) else []
        records = [r if isinstance(r, dict) else {"value": r} for r in raw_records]
        fields = [str(f) for f in (arguments.get("fields") or [])]
        if not fields and records:
            seen: list[str] = []
            for rec in records:
                for k in rec.keys():
                    if str(k) not in seen:
                        seen.append(str(k))
            fields = seen

        csv_text = _records_to_csv(fields, records)
        extraction = {
            "title": title,
            "fields": fields,
            "records": records,
            "csv": csv_text,
            "row_count": len(records),
        }
        side_effects["extractions"].append(extraction)
        return json.dumps(
            {
                "status": "saved",
                "title": title,
                "row_count": len(records),
                "fields": fields,
            },
            ensure_ascii=False,
        ), side_effects

    if name == "safe_calculator":
        expr = str(arguments.get("expression", "")).strip()
        try:
            val = safe_eval_math(expr)
            return json.dumps({"expression": expr, "result": val}), side_effects
        except Exception as exc:
            return json.dumps({"expression": expr, "error": str(exc)}), side_effects

    return json.dumps({"error": f"Unknown tool '{name}'"}), side_effects
