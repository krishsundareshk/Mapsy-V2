"""System-1 Decision Model router powered by Kev-0.8B (POST /v1/systemone, TypeSafe-compatible)."""
from __future__ import annotations

import os
import time
from typing import Any

import httpx

DEFAULT_KEV_URL = os.getenv("KEV_URL", "http://localhost:8008/v1/systemone")

_STRATEGY_FOR_CASE = {
    "structured_doc": "soft_prior_hac",
    "book": "book_hac_leiden",
    "slide_deck": "slide_leiden",
    "flat_doc": "flat_hac",
    "scanned": "scanned_ocr_hac",
}


def _call_kev(state: Any, questions: dict[str, Any], kev_url: str = DEFAULT_KEV_URL, timeout_s: float = 60.0) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(kev_url, json={"state": state, "model": "kev-latest", "questions": questions})
        resp.raise_for_status()
        data = resp.json()
    return data, (time.perf_counter() - t0) * 1000.0


def route_with_kev(meta: dict[str, Any], kev_url: str = DEFAULT_KEV_URL) -> dict[str, Any]:
    """Use Kev-0.8B System-1 decision model to classify parse_mode, doc_case, and topic_strategy from PyMuPDF metadata."""
    state = {
        "file_name": meta["file_name"],
        "page_count": meta["page_count"],
        "creator": meta["creator"],
        "producer": meta["producer"],
        "page_size": f"{meta['median_width']}x{meta['median_height']}",
        "landscape_page_share": meta["landscape_page_share"],
        "median_words_per_page": meta["median_words_per_page"],
        "near_empty_page_share": meta["near_empty_page_share"],
        "mean_image_area_share": meta["mean_image_area_share"],
        "has_toc": meta["has_toc"],
        "toc_count": meta["toc_count"],
        "toc_l1_count": meta["toc_l1_count"],
        "toc_sample": [e["title"] for e in (meta.get("toc_entries") or [])[:12]],
        "body_font_size": meta["body_font_size"],
        "sampled_heading_spans": meta["sampled_heading_spans"],
    }
    questions = {
        "parse_mode": {
            "type": "choice",
            "instructions": "Select the PDF parser mode based on whether text is already extractable or the PDF is scanned/image-only.",
            "criteria": {
                "local": "Text is digitally embedded (near_empty_page_share < 0.5); standard fast local parsing works.",
                "hybrid": "PDF is scanned or image-only (near_empty_page_share >= 0.5); requires OCR hybrid parsing.",
            },
        },
        "doc_case": {
            "type": "choice",
            "instructions": "Classify this PDF into the single best structural category for topic modeling.",
            "criteria": {
                "structured_doc": "Research paper, technical article, or report (<= 40 pages) with embedded TOC or clear headings.",
                "book": "Long textbook or manual (> 40 pages) with multi-chapter TOC.",
                "slide_deck": "Presentation slides: landscape pages (landscape_page_share >= 0.6) or slide creator with <= 120 words per page.",
                "flat_doc": "Unstructured prose essay or notes with no TOC and almost no heading spans.",
                "scanned": "Image-only or scanned document where near_empty_page_share >= 0.5.",
            },
        },
    }

    data, latency_ms = _call_kev(state, questions, kev_url=kev_url)
    answers = data.get("answers") or data

    pm_ans = answers.get("parse_mode") or {}
    dc_ans = answers.get("doc_case") or {}
    parse_mode = str(pm_ans.get("answer") or "local")
    doc_case = str(dc_ans.get("answer") or "structured_doc")
    if parse_mode not in {"local", "hybrid"}:
        parse_mode = "hybrid" if doc_case == "scanned" else "local"
    if doc_case not in _STRATEGY_FOR_CASE:
        doc_case = "structured_doc"

    return {
        "router": "jaredpalmer/kev-0.8b",
        "kev_latency_ms": round(latency_ms, 2),
        "parse_mode": parse_mode,
        "doc_case": doc_case,
        "topic_strategy": _STRATEGY_FOR_CASE[doc_case],
        "needs_ocr": parse_mode == "hybrid" or doc_case == "scanned",
        "probabilities": {
            "parse_mode": pm_ans.get("probabilities") or {},
            "doc_case": dc_ans.get("probabilities") or {},
        },
        "reasons": [
            f"Kev-0.8B selected doc_case={doc_case} (conf={dc_ans.get('confidence')}), "
            f"parse_mode={parse_mode} (conf={pm_ans.get('confidence')}) in {latency_ms:.1f}ms"
        ],
    }


def classify_boilerplate_kev(
    title: str,
    word_count: int,
    citation_density: float,
    preview: str,
    kev_url: str = DEFAULT_KEV_URL,
) -> tuple[bool, float, float]:
    """Ask Kev-0.8B (Noul yes/no) whether a section is boilerplate (References/Acknowledgements/Copyright/Index)."""
    state = {
        "section_title": title,
        "word_count": word_count,
        "citation_density_per_100_words": citation_density,
        "text_preview": preview[:600],
    }
    questions = {
        "is_boilerplate": {
            "type": "noul",
            "instructions": (
                "Return true ONLY if this section is non-core boilerplate such as References, Bibliography, "
                "Acknowledgements, Copyright, Table of Contents, or Index. Return false for core content sections "
                "like Introduction, Background, Architecture, Methods, Training, Results, or Conclusion."
            ),
        }
    }
    data, latency_ms = _call_kev(state, questions, kev_url=kev_url)
    answers = data.get("answers") or data
    ans = answers.get("is_boilerplate") or {}
    prob_true = float(ans.get("answer") if isinstance(ans.get("answer"), (int, float)) else 0.0)
    return (prob_true >= 0.5), round(prob_true, 4), round(latency_ms, 2)
