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
_FIG_CAPTION_RE = re.compile(r"^\s*(?:#+\s*)?(?:figure|fig\.)\s*\d+\b", re.IGNORECASE)
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _is_valid_heading(txt: str) -> bool:
    if not txt.startswith("#"):
        return False
    stripped = txt.lstrip("#").strip()
    return len(_ALNUM_RE.findall(stripped)) >= 2 and len(stripped) <= 140


def _is_diagram_token(txt: str) -> bool:
    """Detect isolated diagram/figure labels (1-3 short tokens, no sentence-ending punctuation)."""
    if txt.startswith("#") or txt.startswith("|"):
        return False
    words = txt.split()
    return len(txt) < 28 and len(words) <= 3 and not txt.endswith((".", "?", "!"))


def parse_pdf_markdown(
    pdf_path: str | Path,
    parse_mode: str = "local",
    hybrid_url: str | None = None,
) -> tuple[str, float]:
    """Parse a single PDF into page-delimited Markdown via opendataloader-pdf (local or hybrid)."""
    p = Path(pdf_path).resolve()
    t0 = time.perf_counter()
    md_text = ""
    kwargs: dict[str, Any] = {
        "input_path": [str(p)],
        "format": "markdown",
        "markdown_page_separator": f"\n{_PAGE_SEP}\n",
        "quiet": True,
    }
    if parse_mode == "hybrid":
        # shortcut: uses hybrid_fallback=True so offline machines degrade cleanly if no Docling backend is running
        kwargs["hybrid"] = "docling-fast"
        kwargs["hybrid_fallback"] = True
        if hybrid_url:
            kwargs["hybrid_url"] = hybrid_url

    with tempfile.TemporaryDirectory(prefix="mapsy_odl_md_") as tmp_dir:
        kwargs["output_dir"] = tmp_dir
        opendataloader_pdf.convert(**kwargs)
        out_dir = Path(tmp_dir)
        candidate = out_dir / f"{p.stem}.md"
        if not candidate.exists():
            matches = list(out_dir.glob(f"{p.stem}*.md"))
            candidate = matches[0] if matches else candidate
        if candidate.exists():
            md_text = candidate.read_text(encoding="utf-8")
    return md_text, (time.perf_counter() - t0) * 1000.0


def extract_elements_from_markdown(
    md_text: str,
    ignore_figure_captions: bool = True,
    coalesce: bool = True,
) -> list[dict[str, Any]]:
    """Convert page-delimited Markdown into clean paragraph-wise elements with stable p1..pN IDs."""
    chunks = md_text.split(_PAGE_SEP)
    if chunks and not chunks[0].strip():
        chunks = chunks[1:]

    raw_blocks: list[dict[str, Any]] = []
    for page_idx, page_md in enumerate(chunks, start=1):
        for block in re.split(r"\n\s*\n", page_md):
            txt = block.strip()
            if not txt:
                continue
            if ignore_figure_captions and _FIG_CAPTION_RE.match(txt):
                continue
            if _is_valid_heading(txt):
                etype = "heading"
                txt = txt.lstrip("#").strip()
            elif txt.startswith("|"):
                etype = "table"
            else:
                etype = "paragraph"
                if txt.startswith("#"):
                    # Demote bogus headings like "###### )"
                    txt = txt.lstrip("#").strip()
                    if not txt:
                        continue
            raw_blocks.append({"type": etype, "page": page_idx, "text": txt})

    if not coalesce:
        return [
            {"id": f"p{i + 1}", "para_idx": i, "type": b["type"], "page": b["page"], "bbox": None, "text": b["text"]}
            for i, b in enumerate(raw_blocks)
        ]

    # 1. Drop runs of >= 5 consecutive diagram/figure word labels (e.g. attention-head plots)
    filtered: list[dict[str, Any]] = []
    i = 0
    while i < len(raw_blocks):
        if raw_blocks[i]["type"] == "paragraph" and _is_diagram_token(raw_blocks[i]["text"]):
            j = i
            while j < len(raw_blocks) and raw_blocks[j]["type"] == "paragraph" and _is_diagram_token(raw_blocks[j]["text"]):
                j += 1
            if j - i >= 5:
                i = j
                continue
        filtered.append(raw_blocks[i])
        i += 1

    # 2. Coalesce broken inline-math / mid-sentence fragments into their parent paragraph
    merged: list[dict[str, Any]] = []
    for b in filtered:
        if (
            merged
            and b["type"] == "paragraph"
            and merged[-1]["type"] == "paragraph"
            and (
                len(b["text"]) < 45
                or (
                    not merged[-1]["text"].rstrip().endswith((".", "?", "!", ":"))
                    and b["text"][0].islower()
                )
            )
        ):
            sep = "" if b["text"][0] in ".,;:)]}" else " "
            merged[-1]["text"] = merged[-1]["text"] + sep + b["text"]
        else:
            merged.append(dict(b))

    return [
        {"id": f"p{idx + 1}", "para_idx": idx, "type": b["type"], "page": b["page"], "bbox": None, "text": b["text"]}
        for idx, b in enumerate(merged)
    ]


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
