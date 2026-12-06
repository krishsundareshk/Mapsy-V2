"""Concept-Graph extraction (surface phrases + MMR diversity) and cross-section semantic linking."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

_NUM_PREFIX_RE = re.compile(r"^\s*\d+(\.\d+)*\.?\s*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SURFACE_PHRASE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\-]{2,}(?:\s+(?:of|for|in|to|per|and|with)\s+[A-Za-z][A-Za-z0-9\-]{2,}|\s+[A-Za-z][A-Za-z0-9\-]{2,}){1,2})\b"
)
_LEADING_STOP_RE = re.compile(
    r"^(?:the|a|an|this|that|these|those|our|their|its|we|in|of|for|to|with|and|or|by|on|at|as|is|are|was|were|be|can|may|also|such|each|both|more|most|very)\s+",
    re.IGNORECASE,
)
_TRAILING_STOP_RE = re.compile(
    r"\s+(?:the|a|an|of|for|in|to|with|and|or|by|on|at|as|is|are|was|were|be|can|may|from|that|this|which)$",
    re.IGNORECASE,
)
_GENERIC_UNIGRAMS = {
    "model", "models", "different", "values", "value", "using", "used", "results", "result",
    "table", "figure", "section", "paper", "work", "number", "example", "method", "methods",
    "approach", "system", "systems", "based", "given", "shown", "large", "small", "first",
    "second", "single", "multiple", "similar", "higher", "lower", "better", "simple", "order",
    "case", "cases", "form", "set", "type", "types", "time", "step", "steps", "part", "level",
}


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _NUM_PREFIX_RE.sub("", s.lower())).strip()


def clean_surface_phrase(raw: str) -> str:
    s = raw.strip(".,;:()[] ")
    for _ in range(3):
        s2 = _LEADING_STOP_RE.sub("", s)
        s2 = _TRAILING_STOP_RE.sub("", s2).strip(".,;:()[] ")
        if s2 == s:
            break
        s = s2
    return s


def mmr_select(
    candidates: list[str],
    c_embs: np.ndarray,
    sec_centroid: np.ndarray,
    k: int,
    lam: float = 0.72,
) -> list[int]:
    """Maximal Marginal Relevance: pick k concepts that are both central to the section and diverse."""
    if len(candidates) <= k:
        return list(range(len(candidates)))
    rel = c_embs @ sec_centroid
    sim_cc = c_embs @ c_embs.T
    selected: list[int] = [int(np.argmax(rel))]
    remaining = set(range(len(candidates))) - set(selected)
    while len(selected) < k and remaining:
        best_i, best_score = -1, -1e9
        for i in remaining:
            max_sim = max(float(sim_cc[i, j]) for j in selected)
            score = lam * float(rel[i]) - (1.0 - lam) * max_sim
            if score > best_score:
                best_score, best_i = score, i
        selected.append(best_i)
        remaining.remove(best_i)
    return selected


def build_concept_skeleton(
    section: dict[str, Any],
    embedder: SentenceTransformer,
    max_concepts: int = 8,
) -> dict[str, Any]:
    """Extract clean surface 2-3 word phrases / domain terms with MMR diversity and build a 2-level concept tree."""
    paras = section["paragraphs"]
    texts = [p["text"] for p in paras]
    raw_joined = " ".join(texts)
    sub_headings = [
        _NUM_PREFIX_RE.sub("", e["text"]).strip()
        for e in section.get("elements") or []
        if e["type"] == "heading" and norm_title(e["text"]) != norm_title(section["title"]) and "=" not in e["text"]
    ]

    phrase_counts: Counter[str] = Counter()
    phrase_surface: dict[str, str] = {}
    for txt in texts:
        for m in _SURFACE_PHRASE_RE.finditer(txt):
            cleaned = clean_surface_phrase(m.group(1))
            words = cleaned.split()
            if not (2 <= len(words) <= 4) or len(cleaned) > 48:
                continue
            if all(w.lower() in _GENERIC_UNIGRAMS for w in words):
                continue
            key = cleaned.lower()
            phrase_counts[key] += 1
            phrase_surface.setdefault(key, cleaned)
    phrase_terms = [phrase_surface[k] for k, _cnt in phrase_counts.most_common(60)]

    uni_terms: list[str] = []
    try:
        vec_u = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 1), max_features=60,
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]{3,}\b",
        )
        X_u = vec_u.fit_transform(texts)
        f_u = vec_u.get_feature_names_out()
        s_u = np.asarray(X_u.sum(axis=0)).ravel()
        for i in np.argsort(s_u)[::-1]:
            w = f_u[i]
            if w.lower() in _GENERIC_UNIGRAMS:
                continue
            if len(w) >= 8 or re.search(rf"\b[A-Z][A-Za-z0-9\-]*{re.escape(w[1:])}\b", raw_joined):
                uni_terms.append(w)
    except ValueError:
        pass

    pool: list[str] = []
    sec_norm = norm_title(section["title"])

    def _add_cand(raw: str) -> None:
        clean = raw.strip(".,;:() ")
        if not (3 <= len(clean) <= 60):
            return
        low = clean.lower()
        if norm_title(clean) == sec_norm:
            return
        if any(low == c.lower() or low in c.lower() or c.lower() in low for c in pool):
            return
        pool.append(clean.title() if clean.islower() else clean)

    for sh in sub_headings[:5]:
        _add_cand(sh)
    for t in phrase_terms:
        if len(pool) >= max_concepts * 3:
            break
        _add_cand(t)
    for t in uni_terms:
        if len(pool) >= max_concepts * 3:
            break
        _add_cand(t)
    if len(pool) < 3:
        for p in paras[:4]:
            _add_cand(" ".join(p["text"].split()[:4]))

    p_embs = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    sec_centroid = np.mean(p_embs, axis=0)
    sec_centroid = sec_centroid / max(float(np.linalg.norm(sec_centroid)), 1e-9)

    pool_embs = embedder.encode(pool, show_progress_bar=False, normalize_embeddings=True)
    chosen_idx = mmr_select(pool, pool_embs, sec_centroid, k=min(max_concepts, len(pool)))
    candidates = [pool[i] for i in chosen_idx]
    c_embs = pool_embs[chosen_idx]
    sim_cp = c_embs @ p_embs.T

    n_c = len(candidates)
    n_branches = min(4, max(2, n_c // 2))
    if n_c > n_branches and n_branches >= 2:
        branch_labels = AgglomerativeClustering(n_clusters=n_branches, metric="cosine", linkage="average").fit_predict(c_embs)
    else:
        branch_labels = list(range(n_c))

    sid = section["section_id"]
    root_id = f"{sid}_n0"
    nodes: list[dict[str, Any]] = [
        {
            "id": root_id,
            "label": section["title"],
            "parent": None,
            "depth": 0,
            "cited_paragraph_ids": [paras[0]["id"]],
            "evidence": _SENT_SPLIT_RE.split(paras[0]["text"])[0][:220],
        }
    ]

    cluster_members: dict[int, list[int]] = {}
    for ci, lbl in enumerate(branch_labels):
        cluster_members.setdefault(int(lbl), []).append(ci)

    node_counter = 1
    for lbl in sorted(cluster_members):
        branch_parent_id: str | None = None
        for rank_in_cluster, ci in enumerate(cluster_members[lbl]):
            best_p_idx = int(np.argmax(sim_cp[ci]))
            top2 = [int(i) for i in np.argsort(sim_cp[ci])[::-1][:2] if sim_cp[ci][i] > 0.2]
            cites = [paras[i]["id"] for i in (top2 or [best_p_idx])]
            sents = _SENT_SPLIT_RE.split(paras[best_p_idx]["text"])
            ev = next((s for s in sents if candidates[ci].split()[0].lower() in s.lower()), sents[0])[:220]

            nid = f"{sid}_n{node_counter}"
            node_counter += 1
            if rank_in_cluster == 0:
                nodes.append({"id": nid, "label": candidates[ci], "parent": root_id, "depth": 1, "cited_paragraph_ids": cites, "evidence": ev})
                branch_parent_id = nid
            else:
                nodes.append({"id": nid, "label": candidates[ci], "parent": branch_parent_id or root_id, "depth": 2, "cited_paragraph_ids": cites, "evidence": ev})

    edges = [
        {"source": n["parent"], "target": n["id"], "cited_paragraph_ids": n["cited_paragraph_ids"]}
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


def compute_cross_links(
    mindmap: dict[str, Any],
    embedding_model_name: str = "all-MiniLM-L6-v2",
    threshold: float = 0.68,
    max_per_node: int = 2,
) -> list[dict[str, Any]]:
    """Compute cross-section semantic node links across all sections (zero LLM calls)."""
    entries: list[dict[str, Any]] = []
    for sec in mindmap.get("sections") or []:
        for n in sec.get("nodes") or []:
            if int(n.get("depth") or 0) == 0:
                continue
            entries.append({
                "section_id": sec["section_id"],
                "section_title": sec["title"],
                "node_id": n["id"],
                "label": n["label"],
            })
    if len(entries) < 2:
        return []

    embedder = SentenceTransformer(embedding_model_name, device="cpu")
    embs = embedder.encode([e["label"] for e in entries], show_progress_bar=False, normalize_embeddings=True)
    sim = embs @ embs.T

    links: list[dict[str, Any]] = []
    for i, src in enumerate(entries):
        cands = [
            (float(sim[i, j]), entries[j])
            for j in range(len(entries))
            if entries[j]["section_id"] != src["section_id"] and float(sim[i, j]) >= threshold
        ]
        cands.sort(key=lambda x: x[0], reverse=True)
        for score, tgt in cands[:max_per_node]:
            links.append({
                "source_section_id": src["section_id"],
                "source_node_id": src["node_id"],
                "target_section_id": tgt["section_id"],
                "target_section_title": tgt["section_title"],
                "target_node_id": tgt["node_id"],
                "target_label": tgt["label"],
                "similarity": round(score, 4),
            })
    return links
