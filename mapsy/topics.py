"""Deterministic (non-LLM) topic detection using BERTopic + universal importance scoring."""
from __future__ import annotations

import re
import time
from typing import Any

import numpy as np
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

_CITATION_RE = re.compile(r"(\[\d+\]|\(\d{4}\)|arXiv:\d+|doi:|https?://|et al\.)", re.IGNORECASE)


def _citation_density(texts: list[str]) -> float:
    """Universal signal for bibliography/reference clusters: citations per 100 words."""
    joined = " ".join(texts)
    words = max(len(joined.split()), 1)
    hits = len(_CITATION_RE.findall(joined))
    return round((hits / words) * 100.0, 3)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def detect_topics_bertopic(
    elements: list[dict[str, Any]],
    embedding_model_name: str = "all-MiniLM-L6-v2",
    min_para_chars: int = 60,
    min_topic_size: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster document paragraphs into topics using BERTopic (zero LLM calls).

    Runs embedding model on CPU so GPU VRAM stays free for downstream generation.
    Computes universal importance signals (word count, citation density, doc centrality).
    """
    t0 = time.perf_counter()
    paras = [e for e in elements if e["type"] == "paragraph" and len(e["text"]) >= min_para_chars]
    if len(paras) < 6:
        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "embedding_model": embedding_model_name,
            "paragraph_count": len(paras),
            "outlier_count": 0,
            "topics": [],
        }

    docs = [p["text"] for p in paras]
    embedder = SentenceTransformer(embedding_model_name, device="cpu")
    embeddings = embedder.encode(docs, show_progress_bar=False, normalize_embeddings=True)
    doc_centroid = np.mean(embeddings, axis=0)

    # Scale cluster sizes sensibly to document length (works for 15-page papers & 200-page books)
    mts = min_topic_size or max(3, min(10, len(docs) // 12))
    n_neighbors = max(3, min(15, len(docs) // 4))
    umap_model = UMAP(n_neighbors=n_neighbors, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
    hdbscan_model = HDBSCAN(min_cluster_size=mts, min_samples=2, metric="euclidean", cluster_selection_method="eom", prediction_data=True)
    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)

    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        calculate_probabilities=False,
        verbose=False,
    )
    topic_ids, _ = topic_model.fit_transform(docs, embeddings=embeddings)

    # Group paragraphs per discovered topic
    grouped: dict[int, list[int]] = {}
    for idx, tid in enumerate(topic_ids):
        grouped.setdefault(int(tid), []).append(idx)

    topics_out: list[dict[str, Any]] = []
    for tid in sorted(k for k in grouped if k != -1):
        idxs = grouped[tid]
        t_paras = [paras[i] for i in idxs]
        t_texts = [p["text"] for p in t_paras]
        t_centroid = np.mean(embeddings[idxs], axis=0)

        terms = [w for w, _score in (topic_model.get_topic(tid) or [])[:6]]
        word_count = sum(len(t.split()) for t in t_texts)
        cite_dens = _citation_density(t_texts)
        centrality = round(_cosine(t_centroid, doc_centroid), 4)
        # Universal non-hardcoded boilerplate flag: high citation density or tiny word count
        is_boilerplate = (cite_dens >= 4.0) or (word_count < 80)
        pages = [p["page"] for p in t_paras]

        topics_out.append({
            "topic_id": f"bt_{tid}",
            "raw_id": tid,
            "keywords": terms,
            "label": " / ".join(terms[:3]) if terms else f"Topic {tid}",
            "paragraph_count": len(t_paras),
            "paragraph_ids": [p["id"] for p in t_paras],
            "page_span": [min(pages), max(pages)],
            "word_count": word_count,
            "citation_density_per_100w": cite_dens,
            "doc_centrality": centrality,
            "is_boilerplate": is_boilerplate,
        })

    # Sort by first appearance in the document (paragraph order)
    topics_out.sort(key=lambda t: paras.index(next(p for p in paras if p["id"] == t["paragraph_ids"][0])))

    return {
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "embedding_model": embedding_model_name,
        "paragraph_count": len(paras),
        "outlier_count": len(grouped.get(-1, [])),
        "outlier_paragraph_ids": [paras[i]["id"] for i in grouped.get(-1, [])],
        "topics": topics_out,
    }
