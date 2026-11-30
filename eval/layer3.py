"""Layer 3 evaluation: System & LLM usage (derived from llm_calls table)."""
from __future__ import annotations

import math
from typing import Any


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return s[idx]


def compute_layer3_from_calls(
    calls: list[dict[str, Any]],
    doc_node_counts: dict[str, int] | None = None,
    doc_parse_ms: dict[str, float] | None = None,
    doc_page_counts: dict[str, int] | None = None,
    input_cost_per_1m: float = 0.0,
    output_cost_per_1m: float = 0.0,
) -> list[dict[str, Any]]:
    """Derive Layer 3 metrics (tokens, cost, latency, reliability, scaling) from llm_calls."""
    if not calls:
        return []
    doc_node_counts = doc_node_counts or {}
    doc_parse_ms = doc_parse_ms or {}
    doc_page_counts = doc_page_counts or {}

    records: list[dict[str, Any]] = []

    def add(doc: str, stage: str, name: str, val: float, direction: str, scope: str = "document", meta: dict | None = None) -> None:
        records.append({
            "document": doc, "layer": 3, "stage": stage, "scope": scope,
            "name": name, "direction": direction, "tier": "core",
            "needs_reference": False, "role": "target", "value": round(val, 4), "meta": meta or {},
        })

    # Per-document metrics
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for c in calls:
        by_doc.setdefault(c["document"], []).append(c)

    latencies = []
    for doc, dcalls in by_doc.items():
        in_tok = sum(c.get("input_tokens", 0) for c in dcalls)
        out_tok = sum(c.get("output_tokens", 0) for c in dcalls)
        gen_ms = sum(c.get("latency_ms", 0.0) for c in dcalls)
        parse_ms = doc_parse_ms.get(doc, 0.0)
        nodes = max(doc_node_counts.get(doc, 0), 1)
        ctx_limit = max(dcalls[0].get("context_limit", 8192), 1)
        cost = (in_tok * input_cost_per_1m + out_tok * output_cost_per_1m) / 1_000_000.0

        add(doc, "tokens", "input_tokens", float(in_tok), "lower")
        add(doc, "tokens", "output_tokens", float(out_tok), "lower")
        add(doc, "tokens", "tokens_per_node", (in_tok + out_tok) / nodes, "lower")
        add(doc, "tokens", "context_utilization", in_tok / ctx_limit, "lower")
        add(doc, "cost", "cost_usd", cost, "lower")
        add(doc, "cost", "cost_per_node_usd", cost / nodes, "lower")
        add(doc, "latency", "llm_latency_ms", gen_ms, "lower")
        add(doc, "latency", "parse_latency_ms", parse_ms, "lower")
        add(doc, "latency", "e2e_latency_ms", gen_ms + parse_ms, "lower")

        pages = doc_page_counts.get(doc, 0)
        if pages > 0 and parse_ms > 0:
            add(doc, "scaling", "parser_sec_per_page", (parse_ms / 1000.0) / pages, "lower")

        for c in dcalls:
            latencies.append(float(c.get("latency_ms", 0.0)))

    # Run-level reliability & latency percentiles
    n = len(calls)
    first_attempts = [c for c in calls if int(c.get("attempt_number", 1)) == 1]
    first_valid = sum(1 for c in first_attempts if c.get("output_valid")) / max(len(first_attempts), 1)
    retries = sum(1 for c in calls if int(c.get("attempt_number", 1)) > 1) / n
    truncated = sum(1 for c in calls if c.get("finish_reason") == "length") / n
    empty = sum(1 for c in calls if c.get("error") == "empty_response") / n
    timeouts = sum(1 for c in calls if c.get("finish_reason") == "timeout") / n

    add("__run__", "reliability", "first_attempt_schema_valid_rate", first_valid, "higher", scope="document")
    add("__run__", "reliability", "retry_rate", retries, "lower", scope="document")
    add("__run__", "reliability", "truncation_rate", truncated, "lower", scope="document")
    add("__run__", "reliability", "empty_response_rate", empty, "lower", scope="document")
    add("__run__", "reliability", "timeout_rate", timeouts, "lower", scope="document")
    add("__run__", "latency", "call_latency_p50_ms", _percentile(latencies, 50), "lower", scope="document")
    add("__run__", "latency", "call_latency_p95_ms", _percentile(latencies, 95), "lower", scope="document")

    return records
