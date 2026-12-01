"""PDF parsing via opendataloader-pdf (local mode, batch-friendly)."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import opendataloader_pdf


def parse_pdfs_batch(pdf_paths: list[str | Path]) -> tuple[dict[str, dict[str, Any]], float]:
    """Parse one or more PDFs in a single opendataloader-pdf JVM invocation.

    Returns (mapping of str(path) -> parsed JSON dict, total_elapsed_ms).
    """
    paths = [Path(p).resolve() for p in pdf_paths]
    if not paths:
        return {}, 0.0

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="mapsy_odl_") as tmp_dir:
        opendataloader_pdf.convert(
            input_path=[str(p) for p in paths],
            output_dir=tmp_dir,
            format="json",
            quiet=True,
        )
        out_dir = Path(tmp_dir)
        for p in paths:
            candidate = out_dir / f"{p.stem}.json"
            if not candidate.exists():
                matches = list(out_dir.glob(f"{p.stem}*.json"))
                candidate = matches[0] if matches else candidate
            if candidate.exists():
                results[str(p)] = json.loads(candidate.read_text(encoding="utf-8"))
            else:
                results[str(p)] = {}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, elapsed_ms


def parse_pdf(pdf_path: str | Path) -> tuple[dict[str, Any], float]:
    """Parse a single PDF and return (parsed_json, elapsed_ms)."""
    resolved = str(Path(pdf_path).resolve())
    batch, elapsed_ms = parse_pdfs_batch([resolved])
    return batch.get(resolved, {}), elapsed_ms


import re

_PAGE_SEP = "<!-- MAPSY_PAGE_BREAK -->"


def parse_pdf_markdown(pdf_path: str | Path) -> tuple[str, float]:
    """Parse a single PDF into page-delimited Markdown via opendataloader-pdf."""
    p = Path(pdf_path).resolve()
    t0 = time.perf_counter()
    md_text = ""
    with tempfile.TemporaryDirectory(prefix="mapsy_odl_md_") as tmp_dir:
        opendataloader_pdf.convert(
            input_path=[str(p)],
            output_dir=tmp_dir,
            format="markdown",
            markdown_page_separator=f"\n{_PAGE_SEP}\n",
            quiet=True,
        )
        out_dir = Path(tmp_dir)
        candidate = out_dir / f"{p.stem}.md"
        if not candidate.exists():
            matches = list(out_dir.glob(f"{p.stem}*.md"))
            candidate = matches[0] if matches else candidate
        if candidate.exists():
            md_text = candidate.read_text(encoding="utf-8")
    return md_text, (time.perf_counter() - t0) * 1000.0


def extract_elements_from_markdown(md_text: str) -> list[dict[str, Any]]:
    """Convert page-delimited Markdown into ordered element dicts with stable p1..pN IDs."""
    chunks = md_text.split(_PAGE_SEP)
    if chunks and not chunks[0].strip():
        chunks = chunks[1:]
    elements: list[dict[str, Any]] = []
    for page_idx, page_md in enumerate(chunks, start=1):
        for block in re.split(r"\n\s*\n", page_md):
            txt = block.strip()
            if not txt:
                continue
            etype = "heading" if txt.startswith("#") else ("table" if txt.startswith("|") else "paragraph")
            elements.append({
                "id": f"p{len(elements) + 1}",
                "type": etype,
                "page": page_idx,
                "bbox": None,
                "text": txt,
            })
    return elements


def extract_elements(doc_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten opendataloader-pdf JSON tree into ordered element dicts with stable IDs."""
    elements: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        content = node.get("content") or node.get("text") or ""
        node_type = str(node.get("type", "unknown")).lower()
        page = node.get("page number") or node.get("page_number") or node.get("page")
        bbox = node.get("bounding box") or node.get("bbox")
        if isinstance(content, str) and content.strip():
            elements.append(
                {
                    "id": f"p{len(elements) + 1}",
                    "type": node_type,
                    "page": int(page) if page is not None else 1,
                    "bbox": bbox,
                    "text": content.strip(),
                }
            )
        elif node_type in {"image", "figure", "table", "formula", "equation"}:
            elements.append(
                {
                    "id": f"e{len(elements) + 1}",
                    "type": node_type,
                    "page": int(page) if page is not None else 1,
                    "bbox": bbox,
                    "text": "",
                }
            )
        for key in ("kids", "children", "elements", "pages", "rows", "cells"):
            if key in node:
                walk(node[key])

    walk(doc_json)
    return elements
