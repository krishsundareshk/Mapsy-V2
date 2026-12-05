"""Stage 2: Unified Topic Segmentation (Soft-Prior Contiguous HAC / Semantic Graph) + Concept-Graph Skeleton Builder."""
from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from mapsy.router_kev import DEFAULT_KEV_URL, classify_boilerplate_kev

_CITATION_RE = re.compile(r"(\[\d+\]|\(\d{4}\)|arXiv:\d+|doi:|https?://|et al\.)", re.IGNORECASE)
_NUM_PREFIX_RE = re.compile(r"^\s*\d+(\.\d+)*\.?\s*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _NUM_PREFIX_RE.sub("", s.lower())).strip()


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
        if not groups or groups[-1][0]["_lbl"] != int(lbl):
            p_copy = dict(p)
            p_copy["_lbl"] = int(lbl)
            groups.append([p_copy])
        else:
            p_copy = dict(p)
            p_copy["_lbl"] = int(lbl)
            groups[-1].append(p_copy)
    for g in groups:
        for item in g:
            item.pop("_lbl", None)
    return groups


def _anchor_toc_and_headings(
    elements: list[dict[str, Any]],
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Soft-prior anchor matching: align L1 TOC bookmarks (or top-level clean headings) to exact element indices."""
    toc_l1 = [e for e in (meta.get("toc_entries") or []) if e["level"] == 1]
    anchors: list[tuple[int, str]] = []

    if toc_l1:
        used_idx: set[int] = set()
        for entry in toc_l1:
            target = _norm_title(entry["title"])
            t_page = entry["page"]
            best_idx, best_score = None, 0.0
            for i, el in enumerate(elements):
                if i in used_idx or abs(el["page"] - t_page) > 1:
                    continue
                if el["type"] != "heading" and len(el["text"]) > 120:
                    continue
                cand = _norm_title(el["text"])
                if not cand:
                    continue
                # Exact or token Jaccard match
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
        # Fallback: clean numbered or major Markdown headings (ignore equations with '=' and author lines)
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


def _build_concept_skeleton(
    section: dict[str, Any],
    embedder: SentenceTransformer,
    max_concepts: int = 8,
) -> dict[str, Any]:
    """Concept-Graph Clustering: extract key noun/n-gram concepts + build a 2-level tree with exact paragraph citations."""
    paras = section["paragraphs"]
    texts = [p["text"] for p in paras]
    sub_headings = [
        _NUM_PREFIX_RE.sub("", e["text"]).strip()
        for e in section.get("elements") or []
        if e["type"] == "heading" and _norm_title(e["text"]) != _norm_title(section["title"]) and "=" not in e["text"]
    ]

    # 1. Extract top candidate phrases via TF-IDF (1-3 grams)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 3), max_features=80, token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]{2,}\b")
    try:
        X = vec.fit_transform(texts)
        terms = vec.get_feature_names_out()
        scores = np.asarray(X.sum(axis=0)).ravel()
        ranked_terms = [terms[i] for i in np.argsort(scores)[::-1]]
    except ValueError:
        ranked_terms = []

    # Deduplicate overlapping substrings & prefer subheadings + crisp 1-3 word concepts
    candidates: list[str] = []
    for sh in sub_headings[:5]:
        if 3 <= len(sh) <= 60:
            candidates.append(sh)
    for term in ranked_terms:
        if len(candidates) >= max_concepts + 4:
            break
        low = term.lower()
        if any(low in c.lower() or c.lower() in low for c in candidates):
            continue
        candidates.append(term.title() if term.islower() else term)

    candidates = candidates[:max_concepts]
    if len(candidates) < 3:
        # Guarantee at least 3 child concepts using top paragraph openings
        for p in paras[:4]:
            snippet = " ".join(p["text"].split()[:4]).strip(".,;:")
            if snippet and snippet not in candidates:
                candidates.append(snippet)
            if len(candidates) >= 4:
                break

    # 2. Ground every concept to its best-matching paragraph(s) & representative sentence via embeddings
    p_embs = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    c_embs = embedder.encode(candidates, show_progress_bar=False, normalize_embeddings=True)
    sim_cp = c_embs @ p_embs.T  # (n_concepts, n_paras)

    # 3. Cluster concepts into 2-level hierarchy (3-4 depth-1 branches, rest depth-2 under closest branch)
    n_c = len(candidates)
    n_branches = min(4, max(2, n_c // 2))
    if n_c > n_branches and n_branches >= 2:
        branch_labels = AgglomerativeClustering(n_clusters=n_branches, metric="cosine", linkage="average").fit_predict(c_embs)
    else:
        branch_labels = list(range(n_c))

    sid = section["section_id"]
    root_id = f"{sid}_n0"
    root_cites = [paras[0]["id"]]
    nodes: list[dict[str, Any]] = [
        {
            "id": root_id,
            "label": section["title"],
            "parent": None,
            "depth": 0,
            "cited_paragraph_ids": root_cites,
            "evidence": _SENT_SPLIT_RE.split(paras[0]["text"])[0][:220],
        }
    ]

    # Pick one representative depth-1 parent per cluster, remaining concepts become depth-2 children
    cluster_members: dict[int, list[int]] = {}
    for ci, lbl in enumerate(branch_labels):
        cluster_members.setdefault(int(lbl), []).append(ci)

    node_counter = 1
    for lbl in sorted(cluster_members):
        members = cluster_members[lbl]
        branch_parent_id: str | None = None
        for rank_in_cluster, ci in enumerate(members):
            best_p_idx = int(np.argmax(sim_cp[ci]))
            top2 = [int(i) for i in np.argsort(sim_cp[ci])[::-1][:2] if sim_cp[ci][i] > 0.2]
            cites = [paras[i]["id"] for i in (top2 or [best_p_idx])]
            sents = _SENT_SPLIT_RE.split(paras[best_p_idx]["text"])
            ev = next((s for s in sents if candidates[ci].split()[0].lower() in s.lower()), sents[0])[:220]

            nid = f"{sid}_n{node_counter}"
            node_counter += 1
            if rank_in_cluster == 0:
                nodes.append({
                    "id": nid,
                    "label": candidates[ci],
                    "parent": root_id,
                    "depth": 1,
                    "cited_paragraph_ids": cites,
                    "evidence": ev,
                })
                branch_parent_id = nid
            else:
                nodes.append({
                    "id": nid,
                    "label": candidates[ci],
                    "parent": branch_parent_id or root_id,
                    "depth": 2,
                    "cited_paragraph_ids": cites,
                    "evidence": ev,
                })

    # Candidate parent->child edges (deterministic tree links)
    edges = [
        {
            "source": n["parent"],
            "target": n["id"],
            "cited_paragraph_ids": n["cited_paragraph_ids"],
        }
        for n in nodes
        if n["parent"] is not None
    ]
    return {
        "section_id": sid,
        "title": section["title"],
        "page_range": section["page_range"],
        "paragraph_ids": section["paragraph_ids"],
        "nodes": nodes,
        "candidate_edges": edges,
    }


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

    if strategy in {"soft_prior_hac", "book_hac_leiden"}:
        sections = _anchor_toc_and_headings(elements, meta)

    if not sections:
        # Flat / scanned / slide fallback: Contiguous 1D HAC on paragraphs
        paras = [e for e in elements if e["type"] in {"paragraph", "table"} and len(e["text"]) >= 30]
        if paras:
            embs = embedder.encode([p["text"] for p in paras], show_progress_bar=False, normalize_embeddings=True)
            k = max(2, min(8, len(paras) // 10))
            for idx, grp in enumerate(_contiguous_hac_segments(paras, embs, n_clusters=k), 1):
                pages = [p["page"] for p in grp]
                # Draft title from top TF-IDF term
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

    # Universal boilerplate gate via Kev-0.8B
    kept_skeletons: list[dict[str, Any]] = []
    all_sections_meta: list[dict[str, Any]] = []
    kev_boiler_ms = 0.0

    for sec in sections:
        full_txt = "\n".join(p["text"] for p in sec["paragraphs"])
        wc = len(full_txt.split())
        cd = _citation_density(full_txt)
        is_boiler, prob_yes, kms = classify_boilerplate_kev(sec["title"], wc, cd, full_txt[:600], kev_url=kev_url)
        kev_boiler_ms += kms
        sec_rec = {
            "section_id": sec["section_id"],
            "title": sec["title"],
            "page_range": sec["page_range"],
            "word_count": wc,
            "citation_density": cd,
            "is_boilerplate": is_boiler,
            "kev_boilerplate_prob": prob_yes,
        }
        all_sections_meta.append(sec_rec)
        if not is_boiler:
            kept_skeletons.append(_build_concept_skeleton(sec, embedder=embedder))

    return {
        "strategy": strategy,
        "all_sections": all_sections_meta,
        "skeletons": kept_skeletons,
        "timings_ms": {
            "kev_boilerplate": round(kev_boiler_ms, 2),
            "total": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
