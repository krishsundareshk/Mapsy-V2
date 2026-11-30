"""End-to-end single-call baseline pipeline: PDF -> opendataloader-pdf JSON -> Ollama -> mind map JSON."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from mapsy.llm import DEFAULT_MODEL, generate_mindmap
from mapsy.parser import extract_elements, parse_pdf


def config_hash(model: str, max_chars: int) -> str:
    raw = json.dumps({"pipeline": "single_call_baseline", "model": model, "max_chars": max_chars}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def run_pipeline(
    pdf_path: str | Path,
    model: str = DEFAULT_MODEL,
    max_chars: int = 18000,
    parsed_json: dict[str, Any] | None = None,
    parse_ms: float | None = None,
) -> dict[str, Any]:
    """Run the baseline pipeline on one PDF and return artifacts + timing/LLM metadata."""
    t_total = time.perf_counter()
    if parsed_json is None:
        parsed_json, parse_ms = parse_pdf(pdf_path)
    else:
        parse_ms = parse_ms or 0.0

    elements = extract_elements(parsed_json)
    mindmap, llm_call = generate_mindmap(elements, model=model, max_chars=max_chars)
    total_ms = (time.perf_counter() - t_total) * 1000.0

    return {
        "document": Path(pdf_path).name,
        "parsed_json": parsed_json,
        "elements": elements,
        "mindmap": mindmap,
        "timings_ms": {
            "parse": round(parse_ms, 2),
            "generate": round(llm_call["latency_ms"], 2),
            "total": round(total_ms, 2),
        },
        "llm_calls": [llm_call],
        "config_hash": config_hash(model, max_chars),
        "model": model,
    }
