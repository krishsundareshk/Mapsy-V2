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
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> list[dict[str, Any]]:
    """Derive Layer 3 metrics (tokens, cost, latency, reliability, scaling) from llm_calls."""
    if not calls:
        return []
    doc_node_counts = doc_node_counts or {}
    doc_parse_ms = doc_parse_ms or {}
    doc_page_counts = doc_page_counts or {}

    records: list[dict[str, Any]] = []

    def add(doc: str, stage: str, name: str, val: float | None, direction: str, scope: str = "document", meta: dict | None = None) -> None:
        records.append({
            "document": doc, "layer": 3, "stage": stage, "scope": scope,
            "name": name, "direction": direction, "tier": "core",
            "needs_reference": False, "role": "target", "value": round(val, 4) if val is not None else None, "meta": meta or {},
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
        nodes = doc_node_counts.get(doc, 0)
        # Max per-call context utilization (not sum across calls)
        max_ctx_util = max(
            (c.get("input_tokens", 0) / max(c.get("context_limit", 8192), 1)) for c in dcalls
        )
        cost = (
            (in_tok * input_cost_per_1m + out_tok * output_cost_per_1m) / 1_000_000.0
            if (input_cost_per_1m is not None and output_cost_per_1m is not None)
            else None
        )
        tok_per_sec = (out_tok / (gen_ms / 1000.0)) if gen_ms > 0 else 0.0

        add(doc, "tokens", "input_tokens", float(in_tok), "lower")
        add(doc, "tokens", "output_tokens", float(out_tok), "lower")
        add(doc, "tokens", "tokens_per_node", ((in_tok + out_tok) / nodes) if nodes > 0 else None, "lower")
        add(doc, "tokens", "context_utilization", max_ctx_util, "lower")
        add(doc, "tokens", "tokens_per_sec", tok_per_sec, "higher")
        add(doc, "cost", "cost_usd", cost, "lower")
        add(doc, "cost", "cost_per_node_usd", (cost / nodes) if (cost is not None and nodes > 0) else None, "lower")
        add(doc, "latency", "llm_latency_ms", gen_ms, "lower")
        add(doc, "latency", "parse_latency_ms", parse_ms, "lower")
        add(doc, "latency", "e2e_latency_ms", gen_ms + parse_ms, "lower")

        pages = doc_page_counts.get(doc, 0)
        if pages > 0 and parse_ms > 0:
            add(doc, "scaling", "parser_sec_per_page", (parse_ms / 1000.0) / pages, "lower")

        for c in dcalls:
            latencies.append(float(c.get("latency_ms", 0.0)))

    # Run-level reliability, failure breakdown, waste & latency percentiles
    n = len(calls)
    first_attempts = [c for c in calls if int(c.get("attempt_number", 1)) == 1]
    first_valid = sum(1 for c in first_attempts if c.get("output_valid")) / max(len(first_attempts), 1)
    retries = sum(1 for c in calls if int(c.get("attempt_number", 1)) > 1) / n
    truncated = sum(1 for c in calls if c.get("finish_reason") == "length") / n
    empty = sum(1 for c in calls if c.get("parse_error") == "empty_response" or c.get("error") == "empty_response") / n
    timeouts = sum(1 for c in calls if c.get("finish_reason") == "timeout") / n

    fail_length = sum(1 for c in calls if not c.get("output_valid") and c.get("finish_reason") == "length") / n
    fail_json = sum(
        1 for c in calls
        if not c.get("output_valid")
        and c.get("finish_reason") != "length"
        and "JSONDecodeError" in str(c.get("parse_error") or c.get("error") or "")
    ) / n
    fail_other = sum(1 for c in calls if not c.get("output_valid")) / n - fail_length - fail_json - timeouts
    fail_other = max(0.0, fail_other)

    total_tok = sum(c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in calls)
    wasted_tok = sum(c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in calls if not c.get("output_valid"))
    total_ms = sum(float(c.get("latency_ms", 0.0)) for c in calls)
    wasted_ms = sum(float(c.get("latency_ms", 0.0)) for c in calls if not c.get("output_valid"))

    add("__run__", "reliability", "first_attempt_schema_valid_rate", first_valid, "higher", scope="document")
    add("__run__", "reliability", "retry_rate", retries, "lower", scope="document")
    add("__run__", "reliability", "truncation_rate", truncated, "lower", scope="document")
    add("__run__", "reliability", "empty_response_rate", empty, "lower", scope="document")
    add("__run__", "reliability", "timeout_rate", timeouts, "lower", scope="document")
    add("__run__", "reliability", "fail_length_rate", fail_length, "lower", scope="document")
    add("__run__", "reliability", "fail_json_error_rate", fail_json, "lower", scope="document")
    add("__run__", "reliability", "fail_other_rate", fail_other, "lower", scope="document")
    add("__run__", "reliability", "wasted_tokens_share", (wasted_tok / total_tok) if total_tok > 0 else 0.0, "lower", scope="document")
    add("__run__", "reliability", "wasted_time_share", (wasted_ms / total_ms) if total_ms > 0 else 0.0, "lower", scope="document")
    add("__run__", "latency", "call_latency_p50_ms", _percentile(latencies, 50), "lower", scope="document")
    add("__run__", "latency", "call_latency_p95_ms", _percentile(latencies, 95), "lower", scope="document")

    return records
