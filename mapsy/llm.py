"""Single-call Ollama LLM client for topic-wise mind map generation."""
from __future__ import annotations

import json
import os
from typing import Any

from mapsy.providers import LLMProvider, OllamaProvider

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
DEFAULT_CTX_LIMIT = int(os.getenv("OLLAMA_CTX_LIMIT", "8192"))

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


def _compact_input_json(elements: list[dict[str, Any]], max_chars: int = 18000) -> str:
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


def _compact_outline_for_detection(elements: list[dict[str, Any]], max_chars: int = 12000) -> str:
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
    raw = json.dumps(outline, ensure_ascii=False)
    return raw[:max_chars]


def _compact_markdown_outline(elements: list[dict[str, Any]], max_chars: int = 12000) -> str:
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


def _compact_markdown_section(elements: list[dict[str, Any]], max_chars: int = 12000) -> str:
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


def detect_sections(
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    timeout_s: float = 120.0,
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    seed: int | None = None,
    input_format: str = "json",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run an LLM call to detect proper sections (papers) or chapters (books) across the full PDF."""
    if input_format == "markdown":
        outline_text = _compact_markdown_outline(elements)
        user_msg = f"Document outline (Markdown):\n{outline_text}"
    else:
        outline_text = _compact_outline_for_detection(elements)
        user_msg = f"Document outline:\n{outline_text}"
    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": DETECT_SECTIONS_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        {
            "model": model,
            "format": "json",
            "temperature": 0.1,
            "num_ctx": num_ctx,
            "num_predict": 1024,
            "timeout_s": timeout_s,
            "seed": seed,
        },
    )
    call_meta: dict[str, Any] = {
        "model": model,
        "chapter": "all",
        "stage": "chapter_detection",
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "latency_ms": res.latency_ms,
        "finish_reason": res.finish_reason,
        "attempt_number": 1,
        "output_valid": False,
        "error": res.error,
        "parse_error": None,
        "raw_response": res.text,
        "context_limit": num_ctx,
        "seed": seed,
    }
    if res.error:
        return None, call_meta
    if not res.text.strip():
        call_meta["parse_error"] = "empty_response"
        call_meta["error"] = "empty_response"
        return None, call_meta
    try:
        parsed = json.loads(res.text)
    except json.JSONDecodeError as exc:
        # Preserve provider finish_reason (e.g. "length") separately from JSON parse failure
        call_meta["parse_error"] = f"JSONDecodeError: {exc}"
        call_meta["error"] = call_meta["parse_error"]
        return None, call_meta
    valid = isinstance(parsed, dict) and isinstance(parsed.get("sections"), list) and len(parsed["sections"]) > 0
    call_meta["output_valid"] = valid
    if not valid:
        call_meta["parse_error"] = "invalid_schema"
        call_meta["error"] = "invalid_schema"
    return (parsed if valid else None), call_meta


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


def generate_section_mindmap(
    section: dict[str, Any],
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    max_chars: int = 12000,
    timeout_s: float = 180.0,
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    seed: int | None = None,
    input_format: str = "json",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Generate a rich multi-node mind map for a single section/chapter."""
    pr = section.get("page_range")
    if isinstance(pr, list) and len(pr) >= 2:
        sec_elems = [e for e in elements if pr[0] <= e.get("page", 1) <= pr[1]]
    elif isinstance(pr, list) and len(pr) == 1:
        sec_elems = [e for e in elements if e.get("page", 1) == pr[0]]
    else:
        sec_elems = []
    if not sec_elems:
        sec_elems = elements

    title = str(section.get("title") or "Section")
    if input_format == "markdown":
        payload_text = _compact_markdown_section(sec_elems, max_chars=max_chars)
        user_msg = f"Section title: {title}\nSection Markdown (cite [pN] IDs in cited_paragraph_ids):\n{payload_text}"
    else:
        payload_text = _compact_input_json(sec_elems, max_chars=max_chars)
        user_msg = f"Section title: {title}\nSection JSON:\n{payload_text}"
    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": SECTION_MINDMAP_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        {
            "model": model,
            "format": "json",
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": 2500,
            "timeout_s": timeout_s,
            "seed": seed,
        },
    )
    call_meta: dict[str, Any] = {
        "model": model,
        "chapter": title,
        "stage": "generation",
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "latency_ms": res.latency_ms,
        "finish_reason": res.finish_reason,
        "attempt_number": 1,
        "output_valid": False,
        "error": res.error,
        "parse_error": None,
        "raw_response": res.text,
        "context_limit": num_ctx,
        "seed": seed,
    }
    if res.error:
        return None, call_meta
    if not res.text.strip():
        call_meta["parse_error"] = "empty_response"
        call_meta["error"] = "empty_response"
        return None, call_meta
    try:
        parsed = json.loads(res.text)
    except json.JSONDecodeError as exc:
        # Preserve provider finish_reason (e.g. "length") separately from JSON parse failure
        call_meta["parse_error"] = f"JSONDecodeError: {exc}"
        call_meta["error"] = call_meta["parse_error"]
        return None, call_meta

    nodes = parsed.get("nodes") if isinstance(parsed, dict) else None
    valid = isinstance(nodes, list) and len(nodes) >= 2
    call_meta["output_valid"] = valid
    if not valid:
        call_meta["parse_error"] = "invalid_schema_or_too_few_nodes"
        call_meta["error"] = call_meta["parse_error"]
        return None, call_meta

    return {
        "section_id": section.get("section_id") or title.lower().replace(" ", "_")[:16],
        "title": title,
        "page_range": pr if isinstance(pr, list) else [1, 1],
        "nodes": nodes,
        "edges": parsed.get("edges") or [],
    }, call_meta


def generate_mindmap(
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    max_chars: int = 18000,
    timeout_s: float = 180.0,
    detected_sections: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run an Ollama call to produce section/chapter-wise mind maps.

    Returns (mindmap_dict_or_None, llm_call_record).
    """
    payload_text = _compact_input_json(elements, max_chars=max_chars)
    sec_hint = ""
    if detected_sections and detected_sections.get("sections"):
        sec_hint = f"\nUse these detected sections/chapters:\n{json.dumps(detected_sections['sections'], ensure_ascii=False)}\n"
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": DEFAULT_CTX_LIMIT, "num_predict": 2500},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{sec_hint}Document JSON:\n{payload_text}"},
        ],
    }

    t0 = time.perf_counter()
    call_meta: dict[str, Any] = {
        "model": model,
        "stage": "generation",
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_ms": 0.0,
        "finish_reason": "unknown",
        "attempt_number": 1,
        "output_valid": False,
        "error": None,
        "context_limit": DEFAULT_CTX_LIMIT,
    }

    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(f"{OLLAMA_URL}/api/chat", json=body)
            resp.raise_for_status()
            data = resp.json()
        call_meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        call_meta["input_tokens"] = int(data.get("prompt_eval_count") or 0)
        call_meta["output_tokens"] = int(data.get("eval_count") or 0)
        call_meta["finish_reason"] = str(data.get("done_reason") or ("stop" if data.get("done") else "length"))

        content = (data.get("message") or {}).get("content") or ""
        if not content.strip():
            call_meta["error"] = "empty_response"
            return None, call_meta

        parsed = json.loads(content)
        sections = parsed.get("sections") or parsed.get("topics") if isinstance(parsed, dict) else None
        valid = isinstance(sections, list) and len(sections) > 0
        call_meta["output_valid"] = valid
        if not valid:
            call_meta["error"] = "invalid_schema"
        return parsed, call_meta
    except httpx.TimeoutException:
        call_meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        call_meta["finish_reason"] = "timeout"
        call_meta["error"] = "timeout"
        return None, call_meta
    except Exception as exc:
        call_meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        call_meta["finish_reason"] = "error"
        call_meta["error"] = f"{type(exc).__name__}: {exc}"
        return None, call_meta
