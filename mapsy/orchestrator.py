"""Stage 3: Single-LLM-call orchestrator using LightKGG topology-sorted inline prompts + GCD required-key JSON schema."""
from __future__ import annotations

import json
from typing import Any

from mapsy.llm import DEFAULT_CTX_LIMIT, OLLAMA_URL
from mapsy.prompts import RELATION_VOCAB
from mapsy.providers import LLMProvider, OllamaProvider

ORCHESTRATOR_SYSTEM_PROMPT = f"""You are MAPSY's single-call concept-graph orchestrator.
You receive:
1. A compact Global Document Roadmap (all sections in order).
2. A topology-sorted list of edges (e1..eN) with inline source -> target concept labels and short evidence sentences.

Your task in ONE JSON object strictly following the enforced schema:
- In "global_roles": for EVERY section ID (s1..sK), write 1 crisp sentence (12-20 words) explaining how this section connects to the rest of the document.
- In "edges": for EVERY edge ID (e1..eN), output:
  - "r": exact relation from [{", ".join(RELATION_VOCAB)}]. Prefer specific relations (part_of, enables, uses, causes, contrasts_with, depends_on, leads_to) over "defines".
  - "x": 1 concrete explanation (10-18 words) mentioning BOTH concepts and explaining the mechanism, role, or contrast from the evidence. NEVER write generic "A defines B" or merely restate labels.

Be concise, specific, and factual. Never leave any field empty."""


def _build_dynamic_schema(section_ids: list[str], edge_keys: list[str]) -> dict[str, Any]:
    """Build a strict JSON Schema requiring every section global_role and every edge key (prevents LLM laziness)."""
    edge_item_schema = {
        "type": "object",
        "properties": {
            "r": {"type": "string", "enum": RELATION_VOCAB},
            "x": {"type": "string"},
        },
        "required": ["r", "x"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "global_roles": {
                "type": "object",
                "properties": {sid: {"type": "string"} for sid in section_ids},
                "required": section_ids,
                "additionalProperties": False,
            },
            "edges": {
                "type": "object",
                "properties": {ek: edge_item_schema for ek in edge_keys},
                "required": edge_keys,
                "additionalProperties": False,
            },
        },
        "required": ["global_roles", "edges"],
        "additionalProperties": False,
    }


def _build_lightkgg_prompt(
    doc_title: str,
    skeletons: list[dict[str, Any]],
) -> tuple[str, list[str], list[tuple[str, str, str, str]]]:
    """Build LightKGG context-integrated, topology-sorted edge prompt (zero ID lookup hops)."""
    roadmap_lines = [f"Document: {doc_title}", "Global Roadmap:"]
    section_ids: list[str] = []
    for sk in skeletons:
        section_ids.append(sk["section_id"])
        pr = sk.get("page_range") or [1, 1]
        roadmap_lines.append(f"  {sk['section_id']}: {sk['title']} (pp. {pr[0]}-{pr[-1]})")

    edge_lines = ["", "Edges (sorted top-down along mind-map branches):"]
    edge_index: list[tuple[str, str, str, str]] = []  # (edge_key, section_id, src_id, tgt_id)
    e_num = 1

    for sk in skeletons:
        sid = sk["section_id"]
        id_to_node = {n["id"]: n for n in sk["nodes"]}
        edge_lines.append(f"\n[{sid}: {sk['title']}]")
        # Sort edges top-down by source depth then target depth (topology-aware grouping)
        sorted_edges = sorted(
            sk["candidate_edges"],
            key=lambda e: (id_to_node.get(e["source"], {}).get("depth", 0), id_to_node.get(e["target"], {}).get("depth", 0)),
        )
        for ce in sorted_edges:
            src_n = id_to_node.get(ce["source"])
            tgt_n = id_to_node.get(ce["target"])
            if not src_n or not tgt_n:
                continue
            ek = f"e{e_num}"
            e_num += 1
            edge_index.append((ek, sid, ce["source"], ce["target"]))
            ev = (tgt_n.get("evidence") or src_n.get("evidence") or "")[:130].replace("\n", " ")
            edge_lines.append(f'{ek}: "{src_n["label"]}" -> "{tgt_n["label"]}" | ev: "{ev}"')

    return "\n".join(roadmap_lines + edge_lines), section_ids, edge_index


def orchestrate_single_llm_call(
    doc_title: str,
    skeletons: list[dict[str, Any]],
    model: str = "qwen2.5:7b-instruct-q4_K_M",
    provider: LLMProvider | None = None,
    num_ctx: int = DEFAULT_CTX_LIMIT,
    num_predict: int = 4096,
    timeout_s: float = 240.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run strictly ONE grammar-constrained LLM call across all sections' skeletons and merge deterministically."""
    user_prompt, section_ids, edge_index = _build_lightkgg_prompt(doc_title, skeletons)
    edge_keys = [ek for ek, _, _, _ in edge_index]
    schema = _build_dynamic_schema(section_ids, edge_keys)

    prov = provider or OllamaProvider(base_url=OLLAMA_URL)
    res = prov.generate(
        [
            {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        {
            "model": model,
            "format": schema,  # Grammar-constrained decoding via Ollama JSON Schema
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "timeout_s": timeout_s,
        },
    )

    call_meta: dict[str, Any] = {
        "model": model,
        "chapter": "all_sections_gcd_single_call",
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

    parsed: dict[str, Any] = {}
    if not res.error and res.text.strip():
        try:
            obj = json.loads(res.text)
            if isinstance(obj, dict) and isinstance(obj.get("edges"), dict):
                parsed = obj
                call_meta["output_valid"] = True
            else:
                call_meta["parse_error"] = call_meta["error"] = "invalid_gcd_schema"
        except json.JSONDecodeError as exc:
            call_meta["parse_error"] = call_meta["error"] = f"JSONDecodeError: {exc}"
    elif not res.error:
        call_meta["parse_error"] = call_meta["error"] = "empty_response"

    roles_map = parsed.get("global_roles") if isinstance(parsed.get("global_roles"), dict) else {}
    edges_map = parsed.get("edges") if isinstance(parsed.get("edges"), dict) else {}

    # Map (section_id, src, tgt) -> edge_key
    pair_to_key = {(sid, src, tgt): ek for ek, sid, src, tgt in edge_index}

    sections_out = []
    fallback_edges = 0
    total_edges = 0

    for idx, sk in enumerate(skeletons):
        sid = sk["section_id"]
        nodes_out = [
            {
                "id": n["id"],
                "label": n["label"],
                "parent": n["parent"],
                "depth": n["depth"],
                "cited_paragraph_ids": n["cited_paragraph_ids"],
            }
            for n in sk["nodes"]
        ]
        id_to_node = {n["id"]: n for n in nodes_out}
        edges_out = []
        for ce in sk["candidate_edges"]:
            src, tgt = ce["source"], ce["target"]
            if src not in id_to_node or tgt not in id_to_node:
                continue
            total_edges += 1
            ek = pair_to_key.get((sid, src, tgt))
            e_obj = edges_map.get(ek) if ek else None
            if isinstance(e_obj, dict) and e_obj.get("x") and str(e_obj["x"]).strip():
                rel = str(e_obj.get("r") or "explains").strip()
                if rel not in RELATION_VOCAB:
                    rel = "explains"
                expl = str(e_obj["x"]).strip()
            else:
                fallback_edges += 1
                rel = "part_of"
                expl = f"{id_to_node[tgt]['label']} is a key concept within {id_to_node[src]['label']}."
            edges_out.append({
                "source": src,
                "target": tgt,
                "relation": rel,
                "explanation": expl,
                "cited_paragraph_ids": ce["cited_paragraph_ids"],
            })

        global_role = str(roles_map.get(sid) or f"Section {idx + 1} of {len(skeletons)} in {doc_title}.").strip()
        sections_out.append({
            "section_id": sid,
            "title": sk["title"],
            "page_range": sk["page_range"],
            "global_role": global_role,
            "nodes": nodes_out,
            "edges": edges_out,
        })

    call_meta["fallback_edges"] = fallback_edges
    call_meta["total_edges"] = total_edges
    call_meta["fallback_edge_rate"] = round(fallback_edges / max(total_edges, 1), 4)

    return {"title": doc_title, "doc_type": "paper", "sections": sections_out}, call_meta
