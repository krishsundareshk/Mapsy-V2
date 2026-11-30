"""Single-call Ollama LLM client for topic-wise mind map generation."""
from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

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


def generate_mindmap(
    elements: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    max_chars: int = 18000,
    timeout_s: float = 180.0,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run a single Ollama call to produce topic-wise mind maps.

    Returns (mindmap_dict_or_None, llm_call_record).
    """
    payload_text = _compact_input_json(elements, max_chars=max_chars)
    body = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": DEFAULT_CTX_LIMIT},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document JSON:\n{payload_text}"},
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
