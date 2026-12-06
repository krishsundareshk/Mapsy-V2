"""Deterministic ingest orchestrator: PyMuPDF metadata probe -> router -> opendataloader-pdf parser."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from mapsy.metadata import decide_route, extract_metadata, hybrid_backend_url
from mapsy.parser import extract_elements_from_markdown, parse_pdf_markdown
from mapsy.router_kev import DEFAULT_KEV_URL, route_with_kev


def ingest_document(
    pdf_path: str | Path,
    ignore_figure_captions: bool = True,
    hybrid_url: str | None = None,
    kev_url: str = DEFAULT_KEV_URL,
) -> dict[str, Any]:
    """Orchestrate Stage 0 (PyMuPDF metadata probe) -> Kev-0.8B System-1 router (with offline fallback) -> Markdown parse."""
    p = Path(pdf_path).resolve()
    t0 = time.perf_counter()

    # Stage 0: Fast PyMuPDF metadata probe (<150ms, no JVM)
    meta = extract_metadata(p)
    try:
        route = route_with_kev(meta, kev_url=kev_url)
    except Exception as exc:
        route = decide_route(meta)
        route["router"] = "deterministic_fallback"
        route["kev_latency_ms"] = 0.0
        route["reasons"] = list(route.get("reasons") or []) + [f"Kev-0.8B unreachable ({type(exc).__name__}), used fallback"]

    # Stage 1: Routed opendataloader-pdf Markdown parse
    h_url = hybrid_url or hybrid_backend_url()
    md_text, parse_ms = parse_pdf_markdown(p, parse_mode=route["parse_mode"], hybrid_url=h_url)

    # Slide decks keep slide blocks unmerged; prose docs coalesce broken math/line fragments
    coalesce = route["doc_case"] != "slide_deck"
    elements = extract_elements_from_markdown(
        md_text,
        ignore_figure_captions=ignore_figure_captions,
        coalesce=coalesce,
    )

    headings = [e for e in elements if e["type"] == "heading"]
    paragraphs = [e for e in elements if e["type"] == "paragraph"]
    tables = [e for e in elements if e["type"] == "table"]

    # Post-parse refinement: if pre-parse thought flat_doc but Markdown found >=3 clean headings, upgrade route
    if route["doc_case"] == "flat_doc" and len(headings) >= 3:
        route = dict(route)
        route["doc_case"] = "structured_doc"
        route["topic_strategy"] = "markdown_heading_slicer"
        route["reasons"] = list(route["reasons"]) + [f"upgraded post-parse: found {len(headings)} Markdown headings"]

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "document": p.name,
        "pdf_path": str(p),
        "metadata": meta,
        "route": route,
        "markdown": md_text,
        "elements": elements,
        "stats": {
            "total_elements": len(elements),
            "headings": len(headings),
            "paragraphs": len(paragraphs),
            "tables": len(tables),
            "tiny_elements_lt20": sum(1 for e in elements if len(e["text"]) < 20),
            "tiny_fragment_rate": round(sum(1 for e in elements if len(e["text"]) < 20) / max(len(elements), 1), 4),
        },
        "timings_ms": {
            "probe": meta["probe_ms"],
            "parse": round(parse_ms, 2),
            "total": round(total_ms, 2),
        },
    }
