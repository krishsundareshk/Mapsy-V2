"""Pre-parse PDF metadata extraction (PyMuPDF, <10ms) and deterministic document routing."""
from __future__ import annotations

import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf

_SLIDE_CREATOR_RE = re.compile(r"(powerpoint|keynote|google slides|impress|beamer|slides)", re.IGNORECASE)


def _sample_indices(n: int, k: int = 5) -> list[int]:
    if n <= k:
        return list(range(n))
    step = (n - 1) / (k - 1)
    return sorted({round(i * step) for i in range(k)})


def extract_metadata(pdf_path: str | Path) -> dict[str, Any]:
    """Extract structural, geometric, density, TOC, and typography metadata before JVM parsing."""
    p = Path(pdf_path).resolve()
    t0 = time.perf_counter()

    with pymupdf.open(str(p)) as doc:
        page_count = len(doc)
        raw_meta = doc.metadata or {}
        is_encrypted = bool(doc.is_encrypted)
        raw_toc = doc.get_toc() or []

        widths: list[float] = []
        heights: list[float] = []
        chars_per_page: list[int] = []
        words_per_page: list[int] = []
        image_shares: list[float] = []

        for page in doc:
            w, h = float(page.rect.width), float(page.rect.height)
            widths.append(w)
            heights.append(h)
            txt = page.get_text("text").strip()
            chars_per_page.append(len(txt))
            words_per_page.append(len(txt.split()))
            p_area = max(w * h, 1.0)
            img_area = sum(
                abs(pymupdf.Rect(info["bbox"]).get_area())
                for info in page.get_image_info(xrefs=True)
                if info.get("bbox")
            )
            image_shares.append(min(1.0, img_area / p_area))

        # Typography probe on up to 5 evenly spaced pages
        font_char_counts: Counter[float] = Counter()
        span_sizes: list[tuple[float, str]] = []
        for idx in _sample_indices(page_count, k=5):
            blocks = doc[idx].get_text("dict").get("blocks") or []
            for blk in blocks:
                for line in blk.get("lines") or []:
                    for sp in line.get("spans") or []:
                        stxt = (sp.get("text") or "").strip()
                        if not stxt:
                            continue
                        sz = round(float(sp.get("size") or 0.0), 1)
                        font_char_counts[sz] += len(stxt)
                        span_sizes.append((sz, stxt))

    body_font = font_char_counts.most_common(1)[0][0] if font_char_counts else 0.0
    heading_spans = [
        txt for sz, txt in span_sizes
        if body_font > 0 and sz >= body_font * 1.18 and 3 <= len(txt) <= 120
    ]

    landscape_share = sum(1 for w, h in zip(widths, heights) if w > h) / max(page_count, 1)
    near_empty_share = sum(1 for c in chars_per_page if c < 30) / max(page_count, 1)
    mean_img_share = sum(image_shares) / max(page_count, 1)
    toc_entries = [{"level": int(lvl), "title": str(title).strip(), "page": int(pg)} for lvl, title, pg in raw_toc if str(title).strip()]
    toc_l1 = sum(1 for e in toc_entries if e["level"] == 1)
    toc_max_depth = max((e["level"] for e in toc_entries), default=0)

    return {
        "file_name": p.name,
        "file_size_bytes": p.stat().st_size,
        "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "page_count": page_count,
        "is_encrypted": is_encrypted,
        "title": (raw_meta.get("title") or "").strip(),
        "author": (raw_meta.get("author") or "").strip(),
        "creator": (raw_meta.get("creator") or "").strip(),
        "producer": (raw_meta.get("producer") or "").strip(),
        "median_width": round(statistics.median(widths), 1) if widths else 0.0,
        "median_height": round(statistics.median(heights), 1) if heights else 0.0,
        "landscape_page_share": round(landscape_share, 4),
        "median_words_per_page": round(statistics.median(words_per_page), 1) if words_per_page else 0.0,
        "mean_words_per_page": round(sum(words_per_page) / max(page_count, 1), 1),
        "near_empty_page_share": round(near_empty_share, 4),
        "mean_image_area_share": round(mean_img_share, 4),
        "is_scanned": near_empty_share >= 0.5,
        "has_toc": len(toc_entries) > 0,
        "toc_count": len(toc_entries),
        "toc_l1_count": toc_l1,
        "toc_max_depth": toc_max_depth,
        "toc_entries": toc_entries,
        "body_font_size": body_font,
        "sampled_heading_spans": len(heading_spans),
    }


def decide_route(meta: dict[str, Any]) -> dict[str, Any]:
    """Deterministically select parser mode (local vs hybrid) and document case from metadata."""
    reasons: list[str] = []
    parse_mode = "local"

    if meta["is_scanned"]:
        parse_mode = "hybrid"
        reasons.append(f"near_empty_page_share={meta['near_empty_page_share']} >= 0.5 -> hybrid OCR parse")
        return {
            "parse_mode": parse_mode,
            "doc_case": "scanned",
            "topic_strategy": "post_ocr_heading_or_embedding_seg",
            "needs_ocr": True,
            "reasons": reasons,
        }

    creator_str = f"{meta['creator']} {meta['producer']}"
    is_slide_creator = bool(_SLIDE_CREATOR_RE.search(creator_str))
    is_landscape = meta["landscape_page_share"] >= 0.6
    low_words = meta["median_words_per_page"] <= 120.0

    if (is_landscape and low_words) or (is_slide_creator and low_words):
        reasons.append(
            f"landscape_share={meta['landscape_page_share']}, median_words={meta['median_words_per_page']}, slide_creator={is_slide_creator}"
        )
        return {
            "parse_mode": parse_mode,
            "doc_case": "slide_deck",
            "topic_strategy": "slide_title_grouping",
            "needs_ocr": False,
            "reasons": reasons,
        }

    if meta["has_toc"] and meta["page_count"] > 40:
        reasons.append(f"has_toc (l1={meta['toc_l1_count']}) and page_count={meta['page_count']} > 40")
        return {
            "parse_mode": parse_mode,
            "doc_case": "book",
            "topic_strategy": "toc_chapter_slicer_with_subchunking",
            "needs_ocr": False,
            "reasons": reasons,
        }

    if meta["has_toc"] or meta["sampled_heading_spans"] >= 3:
        if meta["has_toc"]:
            reasons.append(f"has_toc (count={meta['toc_count']}, l1={meta['toc_l1_count']})")
            strategy = "toc_paragraph_slicer"
        else:
            reasons.append(f"no_toc but sampled_heading_spans={meta['sampled_heading_spans']} >= 3")
            strategy = "markdown_heading_slicer"
        return {
            "parse_mode": parse_mode,
            "doc_case": "structured_doc",
            "topic_strategy": strategy,
            "needs_ocr": False,
            "reasons": reasons,
        }

    reasons.append("no_toc and sampled_heading_spans < 3 -> flat/unstructured document")
    return {
        "parse_mode": parse_mode,
        "doc_case": "flat_doc",
        "topic_strategy": "embedding_linear_segmentation",
        "needs_ocr": False,
        "reasons": reasons,
    }


def hybrid_backend_url() -> str | None:
    return os.getenv("ODL_HYBRID_URL") or None
