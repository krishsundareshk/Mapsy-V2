"""LLM call orchestration for section detection and per-section mind map generation."""
from __future__ import annotations

import json
import os
from typing import Any

from mapsy.prompts import (
    DETECT_SECTIONS_PROMPT,
    RELATION_VOCAB,
    SECTION_MINDMAP_PROMPT,
    SYSTEM_PROMPT,
    compact_input_json,
    compact_markdown_outline,
    compact_markdown_section,
    compact_outline_for_detection,
)
from mapsy.providers import LLMProvider, OllamaProvider

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
DEFAULT_CTX_LIMIT = int(os.getenv("OLLAMA_CTX_LIMIT", "8192"))

__all__ = [
    "OLLAMA_URL",
    "DEFAULT_MODEL",
    "DEFAULT_CTX_LIMIT",
    "RELATION_VOCAB",
    "SYSTEM_PROMPT",
    "DETECT_SECTIONS_PROMPT",
    "SECTION_MINDMAP_PROMPT",
    "detect_sections",
    "generate_section_mindmap",
    "generate_mindmap",
]


def _base_call_meta(model: str, chapter: str, stage: str, num_ctx: int, seed: int | None, res: Any) -> dict[str, Any]:
    return {
        "model": model,
        "chapter": chapter,
        "stage": stage,
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "latency_ms": res.latency_ms,
        "finish_reason": res.finish_reason,
        "attempt_number": 1,
        "output_valid": False,
        "error": res.error,
        "parse_error": None,
        "raw_response": res.text,
        "context_limit": num_ctx,
        "seed": seed,
    }


def detect_sections(
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    timeout_s: float = 120.0,
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    seed: int | None = None,
    input_format: str = "json",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run an LLM call to detect proper sections (papers) or chapters (books) across the full PDF."""
    if input_format == "markdown":
        user_msg = f"Document outline (Markdown):\n{compact_markdown_outline(elements)}"
    else:
        user_msg = f"Document outline:\n{compact_outline_for_detection(elements)}"
    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": DETECT_SECTIONS_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        {
            "model": model,
            "format": "json",
            "temperature": 0.1,
            "num_ctx": num_ctx,
            "num_predict": 1024,
            "timeout_s": timeout_s,
            "seed": seed,
        },
    )
    call_meta = _base_call_meta(model, "all", "chapter_detection", num_ctx, seed, res)
    if res.error:
        return None, call_meta
    if not res.text.strip():
        call_meta["parse_error"] = call_meta["error"] = "empty_response"
        return None, call_meta
    try:
        parsed = json.loads(res.text)
    except json.JSONDecodeError as exc:
        call_meta["parse_error"] = call_meta["error"] = f"JSONDecodeError: {exc}"
        return None, call_meta
    valid = isinstance(parsed, dict) and isinstance(parsed.get("sections"), list) and len(parsed["sections"]) > 0
    call_meta["output_valid"] = valid
    if not valid:
        call_meta["parse_error"] = call_meta["error"] = "invalid_schema"
    return (parsed if valid else None), call_meta


def generate_section_mindmap(
    section: dict[str, Any],
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    max_chars: int = 12000,
    timeout_s: float = 180.0,
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    seed: int | None = None,
    input_format: str = "json",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Generate a rich multi-node mind map for a single section/chapter."""
    pr = section.get("page_range")
    if isinstance(pr, list) and len(pr) >= 2:
        sec_elems = [e for e in elements if pr[0] <= e.get("page", 1) <= pr[1]]
    elif isinstance(pr, list) and len(pr) == 1:
        sec_elems = [e for e in elements if e.get("page", 1) == pr[0]]
    else:
        sec_elems = []
    if not sec_elems:
        sec_elems = elements

    title = str(section.get("title") or "Section")
    if input_format == "markdown":
        payload = compact_markdown_section(sec_elems, max_chars=max_chars)
        user_msg = f"Section title: {title}\nSection Markdown (cite [pN] IDs in cited_paragraph_ids):\n{payload}"
    else:
        payload = compact_input_json(sec_elems, max_chars=max_chars)
        user_msg = f"Section title: {title}\nSection JSON:\n{payload}"

    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": SECTION_MINDMAP_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        {
            "model": model,
            "format": "json",
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": 2500,
            "timeout_s": timeout_s,
            "seed": seed,
        },
    )
    call_meta = _base_call_meta(model, title, "generation", num_ctx, seed, res)
    if res.error:
        return None, call_meta
    if not res.text.strip():
        call_meta["parse_error"] = call_meta["error"] = "empty_response"
        return None, call_meta
    try:
        parsed = json.loads(res.text)
    except json.JSONDecodeError as exc:
        call_meta["parse_error"] = call_meta["error"] = f"JSONDecodeError: {exc}"
        return None, call_meta

    nodes = parsed.get("nodes") if isinstance(parsed, dict) else None
    valid = isinstance(nodes, list) and len(nodes) >= 2
    call_meta["output_valid"] = valid
    if not valid:
        call_meta["parse_error"] = call_meta["error"] = "invalid_schema_or_too_few_nodes"
        return None, call_meta

    return {
        "section_id": section.get("section_id") or title.lower().replace(" ", "_")[:16],
        "title": title,
        "page_range": pr if isinstance(pr, list) else [1, 1],
        "nodes": nodes,
        "edges": parsed.get("edges") or [],
    }, call_meta


def generate_mindmap(
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    max_chars: int = 18000,
    timeout_s: float = 180.0,
    detected_sections: dict[str, Any] | None = None,
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    seed: int | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Single-call whole-document mind map generator (legacy baseline path)."""
    payload_text = compact_input_json(elements, max_chars=max_chars)
    sec_hint = ""
    if detected_sections and detected_sections.get("sections"):
        sec_hint = f"\nUse these detected sections/chapters:\n{json.dumps(detected_sections['sections'], ensure_ascii=False)}\n"
    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{sec_hint}Document JSON:\n{payload_text}"},
        ],
        {
            "model": model,
            "format": "json",
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": 2500,
            "timeout_s": timeout_s,
            "seed": seed,
        },
    )
    call_meta = _base_call_meta(model, "all", "generation", num_ctx, seed, res)
    if res.error:
        return None, call_meta
    if not res.text.strip():
        call_meta["parse_error"] = call_meta["error"] = "empty_response"
        return None, call_meta
    try:
        parsed = json.loads(res.text)
    except json.JSONDecodeError as exc:
        call_meta["parse_error"] = call_meta["error"] = f"JSONDecodeError: {exc}"
        return None, call_meta
    sections = parsed.get("sections") or parsed.get("topics") if isinstance(parsed, dict) else None
    valid = isinstance(sections, list) and len(sections) > 0
    call_meta["output_valid"] = valid
    if not valid:
        call_meta["parse_error"] = call_meta["error"] = "invalid_schema"
    return (parsed if valid else None), call_meta
