"""End-to-end single-call baseline pipeline: PDF -> opendataloader-pdf JSON -> Ollama -> mind map JSON."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from mapsy.llm import DEFAULT_CTX_LIMIT, DEFAULT_MODEL, detect_sections, generate_section_mindmap
from mapsy.parser import extract_elements, extract_elements_from_markdown, parse_pdf, parse_pdf_markdown
from mapsy.providers import LLMProvider


def config_hash(model: str, max_chars: int, input_format: str = "json") -> str:
    raw = json.dumps(
        {"pipeline": "per_section_mindmap", "model": model, "max_chars": max_chars, "input_format": input_format},
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def run_pipeline(
    pdf_path: str | Path,
    model: str = DEFAULT_MODEL,
    max_chars: int = 12000,
    parsed_json: dict[str, Any] | None = None,
    parse_ms: float | None = None,
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    seed: int | None = None,
    frozen_sections: list[dict[str, Any]] | None = None,
    input_format: str = "json",
    parsed_markdown: str | None = None,
) -> dict[str, Any]:
    """Parse PDF -> detect sections/chapters (unless frozen) -> generate one multi-node mind map per section."""
    t_total = time.perf_counter()
    if input_format == "markdown":
        if parsed_markdown is None:
            parsed_markdown, parse_ms = parse_pdf_markdown(pdf_path)
        else:
            parse_ms = parse_ms or 0.0
        parsed_json = {"format": "markdown", "markdown": parsed_markdown}
        elements = extract_elements_from_markdown(parsed_markdown)
    else:
        if parsed_json is None:
            parsed_json, parse_ms = parse_pdf(pdf_path)
        else:
            parse_ms = parse_ms or 0.0
        elements = extract_elements(parsed_json)

    llm_calls: list[dict[str, Any]] = []
    detect_ms = 0.0

    if frozen_sections is not None:
        detected = {"title": Path(pdf_path).stem, "doc_type": "paper", "sections": frozen_sections}
        raw_sections = list(frozen_sections)
    else:
        detected, detect_call = detect_sections(
            elements, model=model, provider=provider, num_ctx=num_ctx, seed=seed, input_format=input_format
        )
        llm_calls.append(detect_call)
        detect_ms = detect_call["latency_ms"]
        raw_sections = ((detected or {}).get("sections") or [
            {"section_id": "s1", "title": Path(pdf_path).stem, "page_range": [1, max((e["page"] for e in elements), default=1)]}
        ])[:8]  # shortcut: cap at 8 sections for local 8GB VRAM latency; raise when parallelizing or using faster models

    built_sections = []
    gen_ms_total = 0.0
    for idx, sec in enumerate(raw_sections, 1):
        print(f"  [{idx}/{len(raw_sections)}] Generating mind map: {sec.get('title', 'Section')}...", flush=True)
        sec_map, gen_call = generate_section_mindmap(
            sec, elements, model=model, max_chars=max_chars, provider=provider, num_ctx=num_ctx, seed=seed, input_format=input_format
        )
        llm_calls.append(gen_call)
        gen_ms_total += gen_call["latency_ms"]
        if sec_map:
            built_sections.append(sec_map)

    mindmap = (
        {
            "title": (detected or {}).get("title") or Path(pdf_path).stem,
            "doc_type": (detected or {}).get("doc_type") or "other",
            "sections": built_sections,
        }
        if built_sections
        else None
    )
    total_ms = (time.perf_counter() - t_total) * 1000.0

    return {
        "document": Path(pdf_path).name,
        "parsed_json": parsed_json,
        "elements": elements,
        "detected_sections": detected,
        "expected_sections": raw_sections,
        "mindmap": mindmap,
        "timings_ms": {
            "parse": round(parse_ms, 2),
            "detect": round(detect_ms, 2),
            "generate": round(gen_ms_total, 2),
            "total": round(total_ms, 2),
        },
        "llm_calls": llm_calls,
        "config_hash": config_hash(model, max_chars, input_format=input_format),
        "model": model,
        "input_format": input_format,
    }
