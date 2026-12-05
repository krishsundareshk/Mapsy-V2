"""Stage 3: Single-LLM-call orchestrator polishing a deterministic Concept-Graph skeleton into mind maps."""
from __future__ import annotations

import json
from typing import Any

from mapsy.llm import DEFAULT_CTX_LIMIT, OLLAMA_URL
from mapsy.prompts import RELATION_VOCAB
from mapsy.providers import LLMProvider, OllamaProvider

ORCHESTRATOR_PROMPT = f"""You are MAPSY's single-call graph orchestrator.
You receive a compact multi-section Concept-Graph skeleton extracted from a document.
Each section has pre-grounded nodes (with id, draft label, parent, evidence sentence) and candidate parent->child edges.

Your job in ONE compact JSON response:
1. Refine any awkward draft node labels into clean, concise concept names (2-5 words) grounded in the evidence.
2. For EVERY candidate edge [source, target], assign the best relation from: {", ".join(RELATION_VOCAB)}
   and write ONE concise explanation (10-25 words) mentioning both concepts and explaining HOW they relate based on the evidence.

Output ONLY valid JSON matching this exact compact schema:
{{
  "labels": {{"s1_n1": "Clean Concept Label"}},
  "edges": [
    ["s1_n0", "s1_n1", "part_of", "Concise sentence explaining how s1_n0 relates to s1_n1."]
  ]
}}

Rules:
- Only use node IDs that exist in the input skeleton.
- Only use relations from: {", ".join(RELATION_VOCAB)}.
- Provide an entry in "edges" for every candidate edge in every section.
- Keep explanations crisp (1 sentence) so the full JSON finishes cleanly. No markdown fences, JSON only."""


def _compact_skeleton_payload(skeletons: list[dict[str, Any]]) -> str:
    compact = []
    for sk in skeletons:
        compact.append({
            "section": sk["title"],
            "nodes": [
                {"id": n["id"], "label": n["label"], "parent": n["parent"], "ev": n.get("evidence", "")[:140]}
                for n in sk["nodes"]
            ],
            "candidate_edges": [[e["source"], e["target"]] for e in sk["candidate_edges"]],
        })
    return json.dumps(compact, ensure_ascii=False)


def _merge_patch(
    doc_title: str,
    skeletons: list[dict[str, Any]],
    patch: dict[str, Any] | None,
) -> dict[str, Any]:
    """Deterministically apply LLM label & edge patch onto the grounded skeleton."""
    labels_map = (patch or {}).get("labels") if isinstance((patch or {}).get("labels"), dict) else {}
    raw_edges = (patch or {}).get("edges") if isinstance((patch or {}).get("edges"), list) else []

    edge_lookup: dict[tuple[str, str], tuple[str, str]] = {}
    for item in raw_edges:
        if isinstance(item, list) and len(item) >= 4:
            src, tgt, rel, expl = str(item[0]), str(item[1]), str(item[2]).strip(), str(item[3]).strip()
            if rel not in RELATION_VOCAB:
                rel = "explains"
            edge_lookup[(src, tgt)] = (rel, expl)

    sections_out = []
    for sk in skeletons:
        nodes_out = []
        id_to_node: dict[str, dict[str, Any]] = {}
        for n in sk["nodes"]:
            nid = n["id"]
            lbl = str(labels_map.get(nid) or n["label"]).strip() or n["label"]
            node_rec = {
                "id": nid,
                "label": lbl,
                "parent": n["parent"],
                "depth": n["depth"],
                "cited_paragraph_ids": n["cited_paragraph_ids"],
            }
            nodes_out.append(node_rec)
            id_to_node[nid] = node_rec

        edges_out = []
        for ce in sk["candidate_edges"]:
            src, tgt = ce["source"], ce["target"]
            if src not in id_to_node or tgt not in id_to_node:
                continue
            rel, expl = edge_lookup.get(
                (src, tgt),
                (
                    "part_of",
                    f"{id_to_node[tgt]['label']} is a key concept within {id_to_node[src]['label']}.",
                ),
            )
            edges_out.append({
                "source": src,
                "target": tgt,
                "relation": rel,
                "explanation": expl,
                "cited_paragraph_ids": ce["cited_paragraph_ids"],
            })

        sections_out.append({
            "section_id": sk["section_id"],
            "title": sk["title"],
            "page_range": sk["page_range"],
            "nodes": nodes_out,
            "edges": edges_out,
        })

    return {"title": doc_title, "doc_type": "paper", "sections": sections_out}


def orchestrate_single_llm_call(
    doc_title: str,
    skeletons: list[dict[str, Any]],
    model: str = "qwen2.5:7b-instruct-q4_K_M",
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    num_predict: int = 3500,
    timeout_s: float = 240.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run strictly ONE LLM call across all sections' skeletons and merge deterministically."""
    payload = _compact_skeleton_payload(skeletons)
    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": ORCHESTRATOR_PROMPT},
            {"role": "user", "content": f"Document: {doc_title}\nSkeleton:\n{payload}"},
        ],
        {
            "model": model,
            "format": "json",
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "timeout_s": timeout_s,
        },
    )
    call_meta: dict[str, Any] = {
        "model": model,
        "chapter": "all_sections_single_call",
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
    }

    patch = None
    if not res.error and res.text.strip():
        try:
            parsed = json.loads(res.text)
            if isinstance(parsed, dict) and isinstance(parsed.get("edges"), list):
                patch = parsed
                call_meta["output_valid"] = True
            else:
                call_meta["parse_error"] = call_meta["error"] = "invalid_patch_schema"
        except json.JSONDecodeError as exc:
            call_meta["parse_error"] = call_meta["error"] = f"JSONDecodeError: {exc}"
    elif not res.error:
        call_meta["parse_error"] = call_meta["error"] = "empty_response"

    mindmap = _merge_patch(doc_title, skeletons, patch)
    return mindmap, call_meta
