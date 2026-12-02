"""Layer 2 evaluation: Map value (Mapsy & NotebookLM on a common plain tree)."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from eval.importers import (
    mindmap_to_plain_tree,
    parse_notebooklm_json,
    parse_notebooklm_markdown,
    parse_notebooklm_opml,
)

__all__ = [
    "mindmap_to_plain_tree",
    "parse_notebooklm_markdown",
    "parse_notebooklm_opml",
    "parse_notebooklm_json",
    "eval_layer2_tree",
    "bootstrap_paired_ci",
    "paired_comparison",
]

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "into", "their", "which", "also",
    "such", "more", "than", "used", "using", "based", "between", "these", "those",
}


def _keywords(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def eval_layer2_tree(
    document: str,
    tree: list[dict[str, Any]],
    source_text: str,
    pdf_path: str | Path | None = None,
    valid_source_text: str | None = None,
    expected_section_count: int | None = None,
    valid_section_count: int | None = None,
) -> list[dict[str, Any]]:
    """Compute Layer 2 faithfulness, coverage, and structure metrics (paper-level + valid-only)."""
    node_count = len(tree)
    records: list[dict[str, Any]] = []

    def add(stage: str, name: str, val: float | None, direction: str, relative_only: bool = False, meta: dict | None = None) -> None:
        records.append({
            "document": document, "layer": 2, "stage": stage, "scope": "document",
            "name": name, "direction": direction, "tier": "core",
            "needs_reference": False, "role": "target", "value": round(val, 4) if val is not None else None,
            "node_count": node_count, "relative_only": relative_only, "meta": meta or {},
        })

    add("structure", "node_count", float(node_count), "higher")

    if node_count == 0:
        # Paper-level: failed sections contribute 0 nodes and 0 coverage
        add("faithfulness", "term_grounding_flag_rate", None, "lower")
        add("faithfulness", "retrieval_support_mean", 0.0, "higher")
        add("coverage", "keyphrase_recall_top30", 0.0, "higher")
        add("coverage", "section_coverage", 0.0, "higher")
        add("structure", "max_depth", 0.0, "lower")
        add("structure", "branching_3_to_7_share", 0.0, "higher")
        add("structure", "mean_label_words", 0.0, "lower")
        add("structure", "duplicate_label_rate", 0.0, "lower")
        add("structure", "sibling_overlap_rate", 0.0, "lower")
        add("structure", "orphan_count", 0.0, "lower")
        return records

    src_words = _keywords(source_text)
    paragraphs = [p.strip() for p in source_text.splitlines() if len(p.strip()) > 30]
    para_sets = [_keywords(p) for p in paragraphs]

    # Faithfulness (distributions/rates, never pass/fail on individual nodes)
    ungrounded = 0
    retrieval_scores = []
    for n in tree:
        nw = _keywords(n["label"])
        if not nw:
            continue
        overlap_ratio = len(nw & src_words) / len(nw)
        if overlap_ratio < 0.5:
            ungrounded += 1
        best_p = max((len(nw & ps) / len(nw) for ps in para_sets), default=0.0)
        retrieval_scores.append(best_p)

    ungrounded_rate = ungrounded / node_count
    retrieval_mean = sum(retrieval_scores) / max(len(retrieval_scores), 1)
    survival = (
        (valid_section_count / expected_section_count)
        if (expected_section_count and valid_section_count is not None)
        else 1.0
    )

    add("faithfulness", "term_grounding_flag_rate", ungrounded_rate, "lower")
    add("faithfulness", "term_grounding_flag_rate_valid_only", ungrounded_rate, "lower")
    add("faithfulness", "retrieval_support_mean", retrieval_mean * survival, "higher")
    add("faithfulness", "retrieval_support_mean_valid_only", retrieval_mean, "higher")

    # Coverage: paper-level over full document + valid-only over surviving sections' text
    word_counts = Counter(w for w in _WORD_RE.findall(source_text.lower()) if w not in _STOPWORDS)
    top_kp = [w for w, _ in word_counts.most_common(30)]
    all_label_words = _keywords(" ".join(n["label"] for n in tree))
    kp_recall = sum(1 for w in top_kp if w in all_label_words) / max(len(top_kp), 1)
    add("coverage", "keyphrase_recall_top30", kp_recall, "higher")
    if valid_source_text:
        v_counts = Counter(w for w in _WORD_RE.findall(valid_source_text.lower()) if w not in _STOPWORDS)
        v_top_kp = [w for w, _ in v_counts.most_common(30)]
        v_kp_recall = sum(1 for w in v_top_kp if w in all_label_words) / max(len(v_top_kp), 1)
        add("coverage", "keyphrase_recall_top30_valid_only", v_kp_recall, "higher")

    if pdf_path and Path(pdf_path).exists():
        pdf = fitz.open(str(pdf_path))
        toc_titles = [title for _lvl, title, _p in pdf.get_toc() if title.strip()]
        pdf.close()
        if toc_titles:
            covered = sum(1 for t in toc_titles if len(_keywords(t) & all_label_words) > 0)
            add("coverage", "section_coverage", covered / len(toc_titles), "higher")

    # Structure
    depths = [n["depth"] for n in tree]
    children_map: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    id_set = {n["id"] for n in tree}
    for n in tree:
        children_map[n["parent"]].append(n)

    internal_branching = [len(ch) for pid, ch in children_map.items() if pid is not None and len(ch) > 0]
    ideal_branch_share = sum(1 for b in internal_branching if 3 <= b <= 7) / max(len(internal_branching), 1)
    mean_label_words = sum(len(n["label"].split()) for n in tree) / node_count

    norm_labels = [n["label"].lower().strip() for n in tree]
    dup_rate = 1.0 - (len(set(norm_labels)) / node_count)

    sib_pairs = 0
    sib_overlaps = 0
    for pid, ch in children_map.items():
        if pid is None or len(ch) < 2:
            continue
        sets = [_keywords(c["label"]) for c in ch]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                sib_pairs += 1
                union = sets[i] | sets[j]
                if union and (len(sets[i] & sets[j]) / len(union)) >= 0.5:
                    sib_overlaps += 1

    orphans = sum(1 for n in tree if n["parent"] is not None and n["parent"] not in id_set)

    add("structure", "max_depth", float(max(depths)), "lower")
    add("structure", "branching_3_to_7_share", ideal_branch_share, "higher")
    add("structure", "mean_label_words", mean_label_words, "lower")
    add("structure", "duplicate_label_rate", dup_rate, "lower")
    add("structure", "sibling_overlap_rate", sib_overlaps / max(sib_pairs, 1), "lower")
    add("structure", "orphan_count", float(orphans), "lower")

    return records


def bootstrap_paired_ci(
    diffs: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean paired difference and bootstrap 95% CI."""
    if not diffs:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean": round(sum(diffs) / n, 4),
        "ci_low": round(means[int(0.025 * n_boot)], 4),
        "ci_high": round(means[int(0.975 * n_boot)], 4),
    }


def paired_comparison(
    metrics_a: list[dict[str, Any]],
    metrics_b: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Per-paper paired differences with bootstrap 95% CIs + win/tie/loss counts."""
    idx_a = {(m["document"], m["name"]): m for m in metrics_a if m["layer"] == 2 and m["value"] is not None}
    idx_b = {(m["document"], m["name"]): m for m in metrics_b if m["layer"] == 2 and m["value"] is not None}

    by_metric: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for key, ma in idx_a.items():
        if key in idx_b:
            by_metric[key[1]].append((ma, idx_b[key]))

    results = []
    for name, pairs in sorted(by_metric.items()):
        direction = pairs[0][0]["direction"]
        relative_only = bool(pairs[0][0].get("relative_only", False))
        diffs = [a["value"] - b["value"] for a, b in pairs]
        wins = ties = losses = 0
        for d in diffs:
            if abs(d) < 1e-9:
                ties += 1
            elif (d > 0 and direction == "higher") or (d < 0 and direction == "lower"):
                wins += 1
            else:
                losses += 1
        ci = bootstrap_paired_ci(diffs)
        results.append({
            "metric": name,
            "direction": direction,
            "relative_only": relative_only,
            "n_papers": len(pairs),
            "mean_a": round(sum(a["value"] for a, _ in pairs) / len(pairs), 4),
            "mean_b": round(sum(b["value"] for _, b in pairs) / len(pairs), 4),
            "mean_nodes_a": round(sum(a.get("node_count") or 0 for a, _ in pairs) / len(pairs), 1),
            "mean_nodes_b": round(sum(b.get("node_count") or 0 for _, b in pairs) / len(pairs), 1),
            "paired_diff": ci["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "wins": wins,
            "ties": ties,
            "losses": losses,
        })
    return results
