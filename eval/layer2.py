"""Layer 2 evaluation: Map value (Mapsy & NotebookLM on a common plain tree)."""
from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "into", "their", "which", "also",
    "such", "more", "than", "used", "using", "based", "between", "these", "those",
}


def mindmap_to_plain_tree(mindmap: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge Mapsy's per-topic maps under one document root: (id, label, parent, depth)."""
    if not mindmap:
        return []
    root_id = "__doc_root__"
    tree = [{"id": root_id, "label": str(mindmap.get("title") or "Document"), "parent": None, "depth": 0}]
    for t_idx, topic in enumerate(mindmap.get("sections") or mindmap.get("topics") or []):
        prefix = f"t{t_idx}_"
        nodes = topic.get("nodes") or []
        for n in nodes:
            nid = prefix + str(n.get("id", ""))
            parent = (prefix + str(n["parent"])) if n.get("parent") else root_id
            depth = int(n.get("depth") or 0) + 1
            tree.append({"id": nid, "label": str(n.get("label", "")).strip(), "parent": parent, "depth": depth})
    return tree


def parse_notebooklm_markdown(md_text: str) -> list[dict[str, Any]]:
    """Convert NotebookLM Chrome-extension Markdown outline into common plain tree."""
    tree: list[dict[str, Any]] = []
    stack: list[tuple[int, str]] = []
    for line in md_text.splitlines():
        m = re.match(r"^(\s*)([-*]|\#+)\s+(.*)$", line)
        if not m:
            continue
        indent_str, marker, label = m.groups()
        depth = len(marker) - 1 if marker.startswith("#") else (len(indent_str) // 2) + 1
        while stack and stack[-1][0] >= depth:
            stack.pop()
        parent = stack[-1][1] if stack else None
        nid = f"nlm_{len(tree)}"
        tree.append({"id": nid, "label": label.strip(), "parent": parent, "depth": len(stack)})
        stack.append((depth, nid))
    return tree


def parse_notebooklm_opml(xml_text: str) -> list[dict[str, Any]]:
    """Convert FreeMind/OPML XML export into common plain tree."""
    root = ET.fromstring(xml_text)
    tree: list[dict[str, Any]] = []

    def walk(elem: ET.Element, parent_id: str | None, depth: int) -> None:
        label = elem.attrib.get("text") or elem.attrib.get("TEXT") or elem.attrib.get("title")
        cur_parent = parent_id
        cur_depth = depth
        if label:
            nid = f"nlm_{len(tree)}"
            tree.append({"id": nid, "label": label.strip(), "parent": parent_id, "depth": depth})
            cur_parent = nid
            cur_depth = depth + 1
        for child in elem:
            walk(child, cur_parent, cur_depth)

    walk(root, None, 0)
    return tree


def parse_notebooklm_json(raw_json: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    """Convert hierarchical JSON export ({name/label/title, children}) into common plain tree."""
    tree: list[dict[str, Any]] = []

    def walk(node: Any, parent_id: str | None, depth: int) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, parent_id, depth)
            return
        if not isinstance(node, dict):
            return
        label = node.get("label") or node.get("name") or node.get("title") or node.get("text")
        cur_parent = parent_id
        cur_depth = depth
        if label:
            nid = f"nlm_{len(tree)}"
            tree.append({"id": nid, "label": str(label).strip(), "parent": parent_id, "depth": depth})
            cur_parent = nid
            cur_depth = depth + 1
        for child in node.get("children") or node.get("nodes") or []:
            walk(child, cur_parent, cur_depth)

    walk(raw_json, None, 0)
    return tree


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
