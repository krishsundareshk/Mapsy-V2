"""Layer 1 evaluation: Pipeline diagnostics (Mapsy only)."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from mapsy.llm import RELATION_VOCAB

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAPTION_RE = re.compile(r"^\s*(figure|fig\.|table)\b", re.IGNORECASE)
_GARBAGE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def _tokens(text: str) -> Counter[str]:
    return Counter(_TOKEN_RE.findall(text.lower()))


def _token_f1(a: str, b: str) -> float:
    ca, cb = _tokens(a), _tokens(b)
    if not ca and not cb:
        return 1.0
    if not ca or not cb:
        return 0.0
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(ca.values())
    rec = overlap / sum(cb.values())
    return 2 * prec * rec / (prec + rec)


def _strip_repeated_headers_footers(pages_lines: list[list[str]]) -> list[str]:
    """Strip first/last lines that repeat on >= 50% of pages (when >= 3 pages)."""
    n = len(pages_lines)
    if n < 3:
        return ["\n".join(lines) for lines in pages_lines]
    firsts = Counter(lines[0].strip() for lines in pages_lines if lines)
    lasts = Counter(lines[-1].strip() for lines in pages_lines if lines)
    hdrs = {k for k, v in firsts.items() if k and v / n >= 0.5}
    ftrs = {k for k, v in lasts.items() if k and v / n >= 0.5}
    cleaned = []
    for lines in pages_lines:
        out = list(lines)
        if out and out[0].strip() in hdrs:
            out = out[1:]
        if out and out[-1].strip() in ftrs:
            out = out[:-1]
        cleaned.append("\n".join(out))
    return cleaned


def _norm_edit_sim(a: str, b: str) -> float:
    a, b = a.lower().strip(), b.lower().strip()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return 1.0 - dp[n] / max(m, n)


def eval_stage1_parsing(
    pdf_path: str | Path,
    parsed_json: dict[str, Any],
    elements: list[dict[str, Any]],
    low_f1_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Stage 1: validity gates, PyMuPDF agreement, counters, stratifiers."""
    doc_name = Path(pdf_path).name
    records: list[dict[str, Any]] = []

    def add(name: str, val: float | None, direction: str, role: str = "target", scope: str = "document", needs_ref: bool = False, meta: dict | None = None) -> None:
        records.append({
            "document": doc_name, "layer": 1, "stage": "parsing", "scope": scope,
            "name": name, "direction": direction, "tier": "core",
            "needs_reference": needs_ref, "role": role, "value": val, "meta": meta or {},
        })

    pdf = fitz.open(str(pdf_path))
    num_pages = len(pdf)
    pymupdf_raw_lines = [page.get_text("text").splitlines() for page in pdf]
    pymupdf_pages = _strip_repeated_headers_footers(pymupdf_raw_lines)

    # Stratifiers from PyMuPDF
    img_area_shares = []
    for page in pdf:
        p_area = max(page.rect.width * page.rect.height, 1.0)
        img_area = sum(abs(fitz.Rect(info["bbox"]).get_area()) for info in page.get_image_info(xrefs=True) if info.get("bbox"))
        img_area_shares.append(min(1.0, img_area / p_area))
    page_rects = [(page.rect.width, page.rect.height) for page in pdf]
    pdf.close()

    # Validity gates
    non_empty = 1.0 if (bool(parsed_json) and any(e.get("text") for e in elements)) else 0.0
    pages_in_range = 1.0 if all(1 <= e.get("page", 1) <= max(num_pages, 1) for e in elements) else 0.0
    boxes_ok = 1.0
    for e in elements:
        bbox = e.get("bbox")
        p_idx = e.get("page", 1) - 1
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and 0 <= p_idx < len(page_rects):
            w, h = page_rects[p_idx]
            if bbox[0] < -5 or bbox[1] < -5 or bbox[2] > w + 5 or bbox[3] > h + 5:
                boxes_ok = 0.0
                break

    add("gate_non_empty", non_empty, "higher", role="gate")
    add("gate_pages_in_range", pages_in_range, "higher", role="gate")
    add("gate_boxes_in_page", boxes_ok, "higher", role="gate")

    # Group parsed text by page
    odl_by_page: dict[int, list[str]] = {i + 1: [] for i in range(num_pages)}
    for e in elements:
        if e.get("text"):
            odl_by_page.setdefault(e["page"], []).append(e["text"])

    scanned_pages = [p + 1 for p, txt in enumerate(pymupdf_pages) if len(txt.strip()) < 30]
    add("scanned_near_empty_page_share", len(scanned_pages) / max(num_pages, 1), "lower", role="gate", meta={"pages": scanned_pages})

    # PyMuPDF agreement (per-page token-overlap F1)
    page_f1s = []
    for idx in range(num_pages):
        odl_txt = "\n".join(odl_by_page.get(idx + 1, []))
        f1 = _token_f1(odl_txt, pymupdf_pages[idx])
        page_f1s.append({"page": idx + 1, "f1": round(f1, 4)})
    mean_f1 = sum(p["f1"] for p in page_f1s) / max(len(page_f1s), 1)
    sorted_pages = sorted(page_f1s, key=lambda x: x["f1"])
    worst_k = max(1, math.ceil(0.05 * len(sorted_pages))) if sorted_pages else 0
    lowest_pages = sorted_pages[: max(worst_k, min(5, len(sorted_pages)))]
    below_share = (
        sum(1 for p in page_f1s if p["f1"] < low_f1_threshold) / max(len(page_f1s), 1)
        if low_f1_threshold is not None
        else None
    )
    add("pymupdf_token_f1_mean", round(mean_f1, 4), "higher", needs_ref=True, meta={"lowest_pages": lowest_pages})
    if below_share is not None:
        add("pymupdf_below_threshold_share", round(below_share, 4), "lower", needs_ref=True, meta={"threshold": low_f1_threshold})

    # Counters
    text_elems = [e["text"] for e in elements if e.get("text")]
    full_text = "\n".join(text_elems)
    total_chars = max(len(full_text), 1)
    garbage_rate = len(_GARBAGE_RE.findall(full_text)) * 1000.0 / total_chars
    tiny_rate = sum(1 for t in text_elems if len(t) < 20) / max(len(text_elems), 1)
    giant_rate = sum(1 for t in text_elems if len(t) > 2500) / max(len(text_elems), 1)

    odl_captions = sum(1 for line in full_text.splitlines() if _CAPTION_RE.match(line))
    ref_captions = sum(1 for p in pymupdf_pages for line in p.splitlines() if _CAPTION_RE.match(line))
    caption_ret = (odl_captions / ref_captions) if ref_captions > 0 else 1.0

    add("garbage_char_per_1k", round(garbage_rate, 4), "lower")
    add("tiny_fragment_rate", round(tiny_rate, 4), "lower")
    add("giant_paragraph_rate", round(giant_rate, 4), "lower")
    add("caption_retention", round(min(caption_ret, 1.0), 4), "higher", needs_ref=True)

    # Stratifiers (diagnostic, not scores)
    table_count = sum(1 for e in elements if e["type"] == "table")
    formula_count = sum(1 for e in elements if e["type"] in {"formula", "equation"})
    add("stratifier_image_area_share", round(sum(img_area_shares) / max(len(img_area_shares), 1), 4), "lower", role="stratifier")
    add("stratifier_table_count", float(table_count), "lower", role="stratifier")
    add("stratifier_formula_count", float(formula_count), "lower", role="stratifier")
    return records


_BOILERPLATE_RE = re.compile(r"\b(references|bibliography|acknowledg(e)?ments?|appendix)\b", re.IGNORECASE)


def eval_stage2_chapters(
    pdf_path: str | Path,
    detected_sections: dict[str, Any] | list[dict[str, Any]] | None,
    elements: list[dict[str, Any]],
    context_budget_chars: int = 18000,
    reference_sections: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Stage 2: score ALL detected_sections (not just surviving maps) vs reference_sections or PyMuPDF TOC."""
    doc_name = Path(pdf_path).name
    records: list[dict[str, Any]] = []
    if isinstance(detected_sections, list):
        topics = detected_sections
    else:
        topics = (detected_sections or {}).get("sections") or (detected_sections or {}).get("topics") or []

    def add(name: str, val: float | None, direction: str, needs_ref: bool = False, meta: dict | None = None) -> None:
        records.append({
            "document": doc_name, "layer": 1, "stage": "chapter_detection", "scope": "chapter",
            "name": name, "direction": direction, "tier": "core",
            "needs_reference": needs_ref, "role": "target", "value": val, "meta": meta or {},
        })

    if reference_sections is not None:
        ref = [(str(r.get("title", "")), int((r.get("page_range") or [1])[0])) for r in reference_sections]
    else:
        pdf = fitz.open(str(pdf_path))
        ref = [(title, page) for _lvl, title, page in pdf.get_toc() if page > 1]
        pdf.close()

    pred_starts = []
    for t in topics:
        pr = t.get("page_range")
        if isinstance(pr, list) and pr:
            pred_starts.append((str(t.get("title", "")), int(pr[0])))

    add("detected_section_count", float(len(topics)), "higher", needs_ref=False)
    boilerplate_hit = 1.0 if any(_BOILERPLATE_RE.search(str(t.get("title", ""))) for t in topics) else 0.0
    add("boilerplate_detected", boilerplate_hit, "lower", needs_ref=False)

    def _score_boundaries(tol: int, suffix: str, ignore_page1: bool) -> None:
        r_list = [r for r in ref if (r[1] > 1 or not ignore_page1)]
        p_list = [p for p in pred_starts if (p[1] > 1 or not ignore_page1)]
        if not r_list:
            return
        matched_ref = set()
        title_sims = []
        hits = 0
        for p_title, p_page in p_list:
            for idx, (r_title, r_page) in enumerate(r_list):
                if idx not in matched_ref and abs(p_page - r_page) <= tol:
                    matched_ref.add(idx)
                    hits += 1
                    title_sims.append(_norm_edit_sim(p_title, r_title))
                    break
        prec = hits / max(len(p_list), 1)
        rec = hits / max(len(r_list), 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        add(f"chapter_precision_{suffix}", round(prec, 4), "higher", needs_ref=True)
        add(f"chapter_recall_{suffix}", round(rec, 4), "higher", needs_ref=True)
        add(f"chapter_f1_{suffix}", round(f1, 4), "higher", needs_ref=True)
        if suffix == "pm1_page" and title_sims:
            add("chapter_title_match", round(sum(title_sims) / len(title_sims), 4), "higher", needs_ref=True)

    if ref:
        ignore_p1 = reference_sections is None
        _score_boundaries(0, "tol0", ignore_page1=ignore_p1)
        _score_boundaries(1, "pm1_page", ignore_page1=ignore_p1)
        add("chapter_over_under_ratio", round(len(pred_starts) / max(len(ref), 1), 4), "lower", needs_ref=True)

    # Reference-free chunkability
    total_chars = sum(len(e.get("text", "")) for e in elements)
    avg_chunk = total_chars / max(len(topics), 1)
    fits = 1.0 if avg_chunk <= context_budget_chars else 0.0
    add("chunkability_fits_budget", fits, "higher", needs_ref=False)
    return records


def eval_stage3_4_and_edges(
    pdf_path: str | Path,
    mindmap: dict[str, Any] | None,
    elements: list[dict[str, Any]],
    expected_sections: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Stages 3-4 deterministic gates + edge quality (both paper-level over all sections AND valid-only)."""
    doc_name = Path(pdf_path).name
    records: list[dict[str, Any]] = []
    valid_elem_ids = {e["id"] for e in elements}

    def add(stage: str, name: str, val: float | None, direction: str, role: str = "gate", relative_only: bool = False) -> None:
        records.append({
            "document": doc_name, "layer": 1, "stage": stage, "scope": "edge" if stage == "edge_quality" else "document",
            "name": name, "direction": direction, "tier": "core",
            "needs_reference": False, "role": role, "value": round(val, 4) if val is not None else None,
            "relative_only": relative_only,
        })

    sections = (mindmap or {}).get("sections") or (mindmap or {}).get("topics") or []
    expected_n = len(expected_sections) if expected_sections else len(sections)
    surviving_n = len(sections)
    survival_rate = (surviving_n / expected_n) if expected_n > 0 else 0.0

    add("generation", "section_survival_rate", survival_rate, "higher", role="gate")
    add("generation", "gate_schema_valid", survival_rate, "higher", role="gate")
    add("generation", "gate_schema_valid_valid_only", 1.0 if surviving_n > 0 else 0.0, "higher", role="gate")
    add("generation", "requested_max_depth", 2.0, "lower", role="target")

    if not sections:
        add("generation", "gate_tree_valid_rate", 0.0, "higher", role="gate")
        add("generation", "gate_tree_valid_rate_valid_only", None, "higher", role="gate")
        add("generation", "max_depth", 0.0, "lower", role="target")
        add("edge_quality", "valid_edge_count", 0.0, "higher", role="target")
        add("edge_quality", "edge_ids_exist_rate", 0.0, "higher", role="gate")
        add("edge_quality", "edge_relation_vocab_rate", 0.0, "higher", role="target")
        add("edge_quality", "edge_explanation_length_ok_rate", 0.0, "higher", role="target")
        add("edge_quality", "edge_endpoint_mention_rate", 0.0, "higher", role="target")
        add("edge_quality", "edge_citation_valid_rate", 0.0, "higher", role="target")
        return records

    tree_valid_count = 0
    max_depth = 0
    edge_total = 0
    edge_ids_ok = 0
    edge_vocab_ok = 0
    edge_len_ok = 0
    edge_endpoint_mention = 0
    edge_cite_valid = 0

    for t in sections:
        nodes = t.get("nodes") or []
        edges = t.get("edges") or []
        id_map = {n.get("id"): n for n in nodes if n.get("id")}
        roots = [n for n in nodes if not n.get("parent")]
        orphans = [n for n in nodes if n.get("parent") and n.get("parent") not in id_map]
        has_cycle = False
        for nid in id_map:
            seen = set()
            cur = nid
            while cur and cur in id_map:
                if cur in seen:
                    has_cycle = True
                    break
                seen.add(cur)
                cur = id_map[cur].get("parent")
        if len(roots) == 1 and not orphans and not has_cycle:
            tree_valid_count += 1
        for n in nodes:
            max_depth = max(max_depth, int(n.get("depth") or 0))

        for e in edges:
            edge_total += 1
            src, tgt = e.get("source"), e.get("target")
            if src in id_map and tgt in id_map:
                edge_ids_ok += 1
                src_lbl = str(id_map[src].get("label", "")).lower()
                tgt_lbl = str(id_map[tgt].get("label", "")).lower()
                expl = str(e.get("explanation", ""))
                if (src_lbl and src_lbl.split()[0] in expl.lower()) or (tgt_lbl and tgt_lbl.split()[0] in expl.lower()):
                    edge_endpoint_mention += 1
            if e.get("relation") in RELATION_VOCAB:
                edge_vocab_ok += 1
            expl_len = len(str(e.get("explanation", "")).strip())
            if 15 <= expl_len <= 400:
                edge_len_ok += 1
            cites = e.get("cited_paragraph_ids") or []
            if cites and all(c in valid_elem_ids for c in cites):
                edge_cite_valid += 1

    # Paper-level (denominator = all expected sections) vs valid-only (denominator = surviving sections)
    add("generation", "gate_tree_valid_rate", tree_valid_count / max(expected_n, 1), "higher", role="gate")
    add("generation", "gate_tree_valid_rate_valid_only", tree_valid_count / surviving_n, "higher", role="gate")
    add("generation", "max_depth", float(max_depth), "lower", role="target")
    add("edge_quality", "valid_edge_count", float(edge_total), "higher", role="target")

    if edge_total > 0:
        # Paper-level scales by survival_rate so failed sections penalize paper-level quality; valid_only is unscaled
        for mname, cnt, role in [
            ("edge_ids_exist_rate", edge_ids_ok, "gate"),
            ("edge_relation_vocab_rate", edge_vocab_ok, "target"),
            ("edge_explanation_length_ok_rate", edge_len_ok, "target"),
            ("edge_endpoint_mention_rate", edge_endpoint_mention, "target"),
            ("edge_citation_valid_rate", edge_cite_valid, "target"),
        ]:
            vo = cnt / edge_total
            add("edge_quality", mname, vo * survival_rate, "higher", role=role)
            add("edge_quality", f"{mname}_valid_only", vo, "higher", role=role)

    return records
