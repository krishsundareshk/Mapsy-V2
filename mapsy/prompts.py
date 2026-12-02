"""Prompt templates, relation vocabulary, and compact input formatters for MAPSY."""
from __future__ import annotations

import json
from typing import Any

RELATION_VOCAB = [
    "is_a",
    "part_of",
    "causes",
    "enables",
    "contrasts_with",
    "depends_on",
    "example_of",
    "defines",
    "explains",
    "uses",
    "extends",
    "leads_to",
]

SYSTEM_PROMPT = f"""You are MAPSY, a section-wise / chapter-wise concept-map generator.
Given a parsed PDF document as JSON elements (each with id, page, type, text),
detect the document's structure and generate ONE mind map per section or chapter:
- For research papers: split by paper sections (e.g., Abstract, Introduction, Background, Methodology / Model Architecture, Experiments, Results, Conclusion).
- For books, textbooks, or manuals: split by chapters based on the Table of Contents / index or chapter headings.

Output ONLY valid JSON matching this exact schema:
{{
  "title": "Document Title",
  "doc_type": "paper" | "book" | "other",
  "sections": [
    {{
      "section_id": "s1",
      "title": "Exact Section or Chapter Title",
      "page_range": [1, 2],
      "nodes": [
        {{"id": "n1", "label": "Short concept label", "parent": null, "depth": 0, "cited_paragraph_ids": ["p1"]}},
        {{"id": "n2", "label": "Sub-concept label", "parent": "n1", "depth": 1, "cited_paragraph_ids": ["p2"]}}
      ],
      "edges": [
        {{
          "source": "n1",
          "target": "n2",
          "relation": "explains",
          "explanation": "One concise sentence explaining how n1 relates to n2 based on the text.",
          "cited_paragraph_ids": ["p1", "p2"]
        }}
      ]
    }}
  ]
}}

Rules:
- Create one entry in "sections" for each major section (papers) or chapter (books) present in the input, using its actual heading/title and page_range [start_page, end_page].
- Each section must be a valid tree: exactly one root node (parent: null, depth: 0); every other node's parent must be an existing node id in the SAME section.
- Every edge's "source" and "target" MUST be exact node IDs defined in the SAME section's "nodes" array (e.g. "n1", "n2"). Never invent node IDs in edges.
- Use only relations from: {", ".join(RELATION_VOCAB)}.
- Every edge must include a clear explanation mentioning the connected concepts (not just restating labels) and cite paragraph IDs from the input.
- Keep node labels concise (2-6 words). No markdown fences, no commentary, JSON only."""

DETECT_SECTIONS_PROMPT = """You are a document structure detector.
Given a compact outline of a parsed PDF (headings and page snippets with page numbers),
identify ONLY the 4 to 8 TOP-LEVEL major sections (for a research paper: e.g. Introduction, Background, Model Architecture, Training, Results, Conclusion — skip subsections, References, and Appendices)
or top-level chapters (for a book/manual: based on TOC/index or chapter headings).

Output ONLY valid JSON matching this exact schema:
{
  "title": "Document Title",
  "doc_type": "paper" | "book" | "other",
  "sections": [
    {"section_id": "s1", "title": "Section or Chapter Title", "page_range": [1, 2]}
  ]
}
Return at most 8 top-level sections. No markdown fences, no commentary, JSON only."""

SECTION_MINDMAP_PROMPT = f"""You are MAPSY, a concept-map generator.
Given ONE section or chapter of a document as JSON elements (each with id, page, type, text),
generate a rich, multi-node mind map for THIS section ONLY.

Output ONLY valid JSON matching this exact schema:
{{
  "nodes": [
    {{"id": "n1", "label": "Section Main Concept", "parent": null, "depth": 0, "cited_paragraph_ids": ["p1"]}},
    {{"id": "n2", "label": "Key Sub-concept", "parent": "n1", "depth": 1, "cited_paragraph_ids": ["p2"]}},
    {{"id": "n3", "label": "Detail or Mechanism", "parent": "n2", "depth": 2, "cited_paragraph_ids": ["p3"]}}
  ],
  "edges": [
    {{
      "source": "n1",
      "target": "n2",
      "relation": "explains",
      "explanation": "One concise sentence explaining how n1 relates to n2 based on the text.",
      "cited_paragraph_ids": ["p1", "p2"]
    }}
  ]
}}

Rules:
- Generate 6 to 12 nodes with depth 0 (1 root), depth 1 (3-5 main branches), and depth 2 (supporting details). Never return just 1 node.
- Valid tree: exactly one root (parent: null, depth: 0); every other node's parent must be an existing node id in "nodes".
- Generate an edge for every parent->child link PLUS 1-3 cross-concept edges where helpful.
- Every edge's "source" and "target" MUST be exact node IDs defined in "nodes" (e.g. "n1", "n2").
- Use only relations from: {", ".join(RELATION_VOCAB)}.
- Every edge must include a clear explanation mentioning both connected concepts and cite paragraph IDs from the input.
- Keep node labels concise (2-6 words). No markdown fences, no commentary, JSON only."""


def compact_input_json(elements: list[dict[str, Any]], max_chars: int = 18000) -> str:
    """Serialize parsed elements compactly to fit local 8GB VRAM context budget.

    shortcut: truncates input at max_chars for single-call baseline; upgrade when adding chapter chunking.
    """
    compact = [
        {"id": e["id"], "page": e["page"], "type": e["type"], "text": e["text"]}
        for e in elements
        if e.get("text")
    ]
    raw = json.dumps(compact, ensure_ascii=False)
    if len(raw) <= max_chars:
        return raw
    trimmed: list[dict[str, Any]] = []
    total = 2
    for item in compact:
        s = json.dumps(item, ensure_ascii=False)
        if total + len(s) + 2 > max_chars:
            break
        trimmed.append(item)
        total += len(s) + 2
    return json.dumps(trimmed, ensure_ascii=False)


def compact_outline_for_detection(elements: list[dict[str, Any]], max_chars: int = 12000) -> str:
    """Build a full-document outline (headings + first snippet per page) so section detection sees all pages."""
    outline: list[dict[str, Any]] = []
    seen_pages: set[int] = set()
    for e in elements:
        txt = e.get("text", "").strip()
        if not txt:
            continue
        is_heading = "heading" in e["type"] or "title" in e["type"] or (len(txt) < 90 and txt[:1].isdigit())
        if is_heading or e["page"] not in seen_pages:
            seen_pages.add(e["page"])
            outline.append({"page": e["page"], "type": e["type"], "text": txt[:200]})
    return json.dumps(outline, ensure_ascii=False)[:max_chars]


def compact_markdown_outline(elements: list[dict[str, Any]], max_chars: int = 12000) -> str:
    """Build a compact Markdown outline (headings + first snippet per page) for section detection."""
    lines: list[str] = []
    seen_pages: set[int] = set()
    for e in elements:
        txt = e.get("text", "").strip()
        if not txt:
            continue
        is_heading = "heading" in e["type"] or "title" in e["type"] or (len(txt) < 90 and txt[:1].isdigit())
        if is_heading or e["page"] not in seen_pages:
            seen_pages.add(e["page"])
            lines.append(f"[page {e['page']}] {txt[:200]}")
    return "\n".join(lines)[:max_chars]


def compact_markdown_section(elements: list[dict[str, Any]], max_chars: int = 12000) -> str:
    """Serialize section elements as clean Markdown paragraphs prefixed with [pN] citation IDs."""
    blocks: list[str] = []
    total = 0
    for e in elements:
        txt = e.get("text", "").strip()
        if not txt:
            continue
        block = f"[{e['id']}] (p.{e['page']}) {txt}"
        if total + len(block) + 2 > max_chars:
            break
        blocks.append(block)
        total += len(block) + 2
    return "\n\n".join(blocks)
