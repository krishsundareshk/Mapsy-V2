"""Stage 2: Routed Topic Segmentation (Soft-Prior TOC/Heading Slicer + Contiguous 1D HAC) + Boilerplate Gate."""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from mapsy.concepts import build_concept_skeleton, compute_cross_links, norm_title
from mapsy.router_kev import DEFAULT_KEV_URL, classify_boilerplate_kev

__all__ = ["segment_and_build_skeleton", "compute_cross_links"]

_CITATION_RE = re.compile(r"(\[\d+\]|\(\d{4}\)|arXiv:\d+|doi:|https?://|et al\.)", re.IGNORECASE)
_NUM_PREFIX_RE = re.compile(r"^\s*\d+(\.\d+)*\.?\s*")


def _citation_density(text: str) -> float:
    words = max(len(text.split()), 1)
    return round(len(_CITATION_RE.findall(text)) * 100.0 / words, 3)


def _contiguous_hac_segments(
    paras: list[dict[str, Any]],
    embeddings: np.ndarray,
    n_clusters: int,
) -> list[list[dict[str, Any]]]:
    """1D-connectivity Ward HAC preserving strict document paragraph order."""
    n = len(paras)
    k = max(1, min(n_clusters, n))
    if k == 1 or n <= 2:
        return [paras]
    conn = np.zeros((n, n), dtype=int)
    for i in range(n - 1):
        conn[i, i + 1] = conn[i + 1, i] = 1
    labels = AgglomerativeClustering(n_clusters=k, connectivity=conn, linkage="ward").fit_predict(embeddings)
    groups: list[list[dict[str, Any]]] = []
    for p, lbl in zip(paras, labels):
        p_copy = dict(p)
        p_copy["_lbl"] = int(lbl)
        if not groups or groups[-1][0]["_lbl"] != int(lbl):
            groups.append([p_copy])
        else:
            groups[-1].append(p_copy)
    for g in groups:
        for item in g:
            item.pop("_lbl", None)
    return groups


def _anchor_toc_and_headings(
    elements: list[dict[str, Any]],
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Align L1 TOC bookmarks (or top-level clean headings) to exact element indices."""
    toc_l1 = [e for e in (meta.get("toc_entries") or []) if e["level"] == 1]
    anchors: list[tuple[int, str]] = []

    if toc_l1:
        used_idx: set[int] = set()
        for entry in toc_l1:
            target = norm_title(entry["title"])
            t_page = entry["page"]
            best_idx, best_score = None, 0.0
            for i, el in enumerate(elements):
                if i in used_idx or abs(el["page"] - t_page) > 1:
                    continue
                if el["type"] != "heading" and len(el["text"]) > 120:
                    continue
                cand = norm_title(el["text"])
                if not cand:
                    continue
                if cand == target or target in cand:
                    score = 1.0 + (0.2 if el["type"] == "heading" else 0.0)
                else:
                    s1, s2 = set(target.split()), set(cand.split())
                    score = (len(s1 & s2) / max(len(s1 | s2), 1)) + (0.1 if el["type"] == "heading" else 0.0)
                if score > best_score:
                    best_score, best_idx = score, i
            if best_idx is not None and best_score >= 0.55:
                used_idx.add(best_idx)
                anchors.append((best_idx, entry["title"]))
        anchors.sort(key=lambda x: x[0])

    if len(anchors) < 2:
        anchors = []
        for i, el in enumerate(elements):
            if el["type"] != "heading":
                continue
            txt = el["text"].strip()
            if "=" in txt or "@" in txt or "∗" in txt or len(txt) < 3:
                continue
            if re.match(r"^(\d+\s+[A-Z]|abstract\b|references\b|introduction\b|conclusion\b)", txt, re.IGNORECASE):
                anchors.append((i, _NUM_PREFIX_RE.sub("", txt).strip() or txt))

    if not anchors:
        return []

    sections: list[dict[str, Any]] = []
    for idx, (start_i, title) in enumerate(anchors):
        end_i = anchors[idx + 1][0] if idx + 1 < len(anchors) else len(elements)
        sec_elems = elements[start_i:end_i]
        paras = [e for e in sec_elems if e["type"] in {"paragraph", "table"} and len(e["text"]) >= 25]
        if not paras:
            continue
        pages = [e["page"] for e in sec_elems]
        sections.append({
            "section_id": f"s{len(sections) + 1}",
            "title": title,
            "page_range": [min(pages), max(pages)],
            "elements": sec_elems,
            "paragraphs": paras,
            "paragraph_ids": [p["id"] for p in paras],
        })
    return sections


def segment_and_build_skeleton(
    ingest: dict[str, Any],
    embedding_model_name: str = "all-MiniLM-L6-v2",
    kev_url: str = DEFAULT_KEV_URL,
) -> dict[str, Any]:
    """Run routed Stage 2 segmentation + Kev-0.8B boilerplate gate + Concept-Graph skeleton builder."""
    t0 = time.perf_counter()
    elements = ingest["elements"]
    meta = ingest["metadata"]
    strategy = ingest["route"]["topic_strategy"]

    embedder = SentenceTransformer(embedding_model_name, device="cpu")
    sections: list[dict[str, Any]] = []

    if strategy in {"soft_prior_hac", "book_hac_leiden", "toc_paragraph_slicer", "markdown_heading_slicer", "toc_chapter_slicer_with_subchunking"}:
        sections = _anchor_toc_and_headings(elements, meta)

    if not sections:
        paras = [e for e in elements if e["type"] in {"paragraph", "table"} and len(e["text"]) >= 30]
        if paras:
            embs = embedder.encode([p["text"] for p in paras], show_progress_bar=False, normalize_embeddings=True)
            k = max(2, min(8, len(paras) // 10))
            for idx, grp in enumerate(_contiguous_hac_segments(paras, embs, n_clusters=k), 1):
                pages = [p["page"] for p in grp]
                try:
                    v = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5)
                    v.fit([p["text"] for p in grp])
                    draft_title = " / ".join(v.get_feature_names_out()[:2]).title()
                except ValueError:
                    draft_title = f"Topic {idx}"
                sections.append({
                    "section_id": f"s{idx}",
                    "title": draft_title,
                    "page_range": [min(pages), max(pages)],
                    "elements": grp,
                    "paragraphs": grp,
                    "paragraph_ids": [p["id"] for p in grp],
                })

    kept_skeletons: list[dict[str, Any]] = []
    all_sections_meta: list[dict[str, Any]] = []
    kev_boiler_ms = 0.0

    for sec in sections:
        full_txt = "\n".join(p["text"] for p in sec["paragraphs"])
        wc = len(full_txt.split())
        cd = _citation_density(full_txt)
        try:
            is_boiler, prob_yes, kms = classify_boilerplate_kev(sec["title"], wc, cd, full_txt[:600], kev_url=kev_url)
        except Exception:
            is_boiler = (cd >= 4.5) or (wc < 50)
            prob_yes, kms = (1.0 if is_boiler else 0.0), 0.0
        kev_boiler_ms += kms
        all_sections_meta.append({
            "section_id": sec["section_id"],
            "title": sec["title"],
            "page_range": sec["page_range"],
            "word_count": wc,
            "citation_density": cd,
            "is_boilerplate": is_boiler,
            "kev_boilerplate_prob": prob_yes,
        })
        if not is_boiler:
            kept_skeletons.append(build_concept_skeleton(sec, embedder=embedder))

    return {
        "strategy": strategy,
        "all_sections": all_sections_meta,
        "skeletons": kept_skeletons,
        "timings_ms": {
            "kev_boilerplate": round(kev_boiler_ms, 2),
            "total": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
