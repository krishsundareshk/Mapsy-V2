"""Self-check tests for MAPSY baseline parser, Layer 1-3 eval, DB, and dashboard API."""
from __future__ import annotations

import tempfile
from pathlib import Path

import fitz

from eval.db import compare_to_previous_best, connect, create_run, get_run_metrics, insert_llm_calls, insert_metrics, set_previous_best
from eval.layer1 import eval_stage1_parsing, eval_stage2_chapters, eval_stage3_4_and_edges
from eval.layer2 import eval_layer2_tree, mindmap_to_plain_tree, paired_comparison, parse_notebooklm_markdown
from eval.layer3 import compute_layer3_from_calls
from eval.run_eval import evaluate_from_artifacts, save_rep_artifacts
from mapsy.llm import generate_section_mindmap
from mapsy.parser import extract_elements, parse_pdf
from mapsy.providers import LLMProvider, ProviderResult


class _TruncatedProvider(LLMProvider):
    def generate(self, messages, params):
        return ProviderResult(text='{"nodes": [{"id": "n1"', input_tokens=1000, output_tokens=2500, finish_reason="length", latency_ms=500.0)


def _make_sample_pdf(path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "1. Introduction\nNeural networks learn representations from data.\nFigure 1: Architecture overview.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "2. Attention Mechanism\nSelf-attention relates tokens across a sequence to compute context.")
    doc.set_toc([[1, "Introduction", 1], [1, "Attention Mechanism", 2]])
    doc.save(str(path))
    doc.close()


def run_checks() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "sample.pdf"
        _make_sample_pdf(pdf_path)

        # 1. Parser check (opendataloader-pdf)
        parsed_json, parse_ms = parse_pdf(pdf_path)
        elements = extract_elements(parsed_json)
        assert elements, "Expected parsed elements from opendataloader-pdf"
        assert parse_ms > 0

        # 2. Sample mindmap matching baseline schema
        mindmap = {
            "title": "Sample Paper",
            "doc_type": "paper",
            "sections": [
                {
                    "section_id": "s1",
                    "title": "Attention Mechanism",
                    "page_range": [2, 2],
                    "nodes": [
                        {"id": "n1", "label": "Self-Attention", "parent": None, "depth": 0, "cited_paragraph_ids": [elements[0]["id"]]},
                        {"id": "n2", "label": "Token Context", "parent": "n1", "depth": 1, "cited_paragraph_ids": [elements[0]["id"]]},
                    ],
                    "edges": [
                        {
                            "source": "n1",
                            "target": "n2",
                            "relation": "enables",
                            "explanation": "Self-attention relates tokens across a sequence to compute token context.",
                            "cited_paragraph_ids": [elements[0]["id"]],
                        }
                    ],
                }
            ],
        }

        # 3. Layer 1
        l1 = (
            eval_stage1_parsing(pdf_path, parsed_json, elements)
            + eval_stage2_chapters(pdf_path, mindmap, elements)
            + eval_stage3_4_and_edges(pdf_path, mindmap, elements)
        )
        assert any(m["name"] == "pymupdf_token_f1_mean" and m["value"] > 0.5 for m in l1)
        assert any(m["name"] == "edge_ids_exist_rate" and m["value"] == 1.0 for m in l1)

        # 4. Layer 2 + NotebookLM parser + paired comparison
        source_text = "\n".join(e["text"] for e in elements if e.get("text"))
        tree_a = mindmap_to_plain_tree(mindmap)
        tree_b = parse_notebooklm_markdown("# Sample Paper\n- Self-Attention\n  - Token Context\n")
        l2_a = eval_layer2_tree("sample.pdf", tree_a, source_text, pdf_path=pdf_path)
        l2_b = eval_layer2_tree("sample.pdf", tree_b, source_text, pdf_path=pdf_path)
        assert all(m["node_count"] == len(tree_a) for m in l2_a)
        paired = paired_comparison(l2_a, l2_b)
        assert len(paired) > 0

        # 5. Layer 3 + SQLite DB + previous-best comparison
        calls = [{
            "document": "sample.pdf", "stage": "generation", "model": "llama3.2:3b",
            "input_tokens": 500, "output_tokens": 200, "latency_ms": 1200.0,
            "finish_reason": "stop", "attempt_number": 1, "output_valid": True, "context_limit": 8192,
        }]
        l3 = compute_layer3_from_calls(calls, doc_node_counts={"sample.pdf": len(tree_a)}, doc_parse_ms={"sample.pdf": parse_ms}, doc_page_counts={"sample.pdf": 2})
        assert any(m["name"] == "first_attempt_schema_valid_rate" and m["value"] == 1.0 for m in l3)

        db_path = Path(tmp) / "test.db"
        with connect(db_path) as conn:
            r1 = create_run(conn, "Mapsy", "abc123", {"generator": "llama3.2:3b"}, "test")
            insert_llm_calls(conn, r1, calls)
            insert_metrics(conn, r1, l1 + l2_a + l3)
            set_previous_best(conn, r1)

            r2 = create_run(conn, "Mapsy", "abc124", {"generator": "llama3.2:3b"}, "test")
            insert_metrics(conn, r2, l1 + l2_a + l3)
            cmp = compare_to_previous_best(conn, r2)
            assert cmp["previous_best_id"] == r1
            assert all(d["no_worse"] for d in cmp["diffs"])
            assert len(get_run_metrics(conn, r1)) == len(l1 + l2_a + l3)

        # 6. Phase 0 checks: preserve finish_reason="length" on JSONDecodeError, max context_utilization, rerun determinism
        sec_map, trunc_call = generate_section_mindmap(
            {"section_id": "s1", "title": "Test", "page_range": [1, 1]},
            elements,
            model="fake",
            provider=_TruncatedProvider(),
        )
        assert sec_map is None
        assert trunc_call["finish_reason"] == "length", f"Expected length, got {trunc_call['finish_reason']}"
        assert "JSONDecodeError" in (trunc_call["parse_error"] or "")
        assert trunc_call["raw_response"].startswith('{"nodes"')

        l3_multi = compute_layer3_from_calls(
            [
                {"document": "sample.pdf", "input_tokens": 4096, "output_tokens": 100, "latency_ms": 1000.0, "finish_reason": "stop", "attempt_number": 1, "output_valid": True, "context_limit": 8192},
                {"document": "sample.pdf", "input_tokens": 2048, "output_tokens": 2500, "latency_ms": 2000.0, "finish_reason": "length", "attempt_number": 1, "output_valid": False, "context_limit": 8192},
            ],
            doc_node_counts={"sample.pdf": 5},
        )
        ctx_util = next(m["value"] for m in l3_multi if m["name"] == "context_utilization")
        trunc_rate = next(m["value"] for m in l3_multi if m["name"] == "truncation_rate")
        cost_val = next(m["value"] for m in l3_multi if m["name"] == "cost_usd")
        assert ctx_util == 0.5, f"Expected max 0.5, got {ctx_util}"
        assert trunc_rate == 0.5, f"Expected 0.5, got {trunc_rate}"
        assert cost_val is None, "Local model cost must be None"

        # Artifact rerun produces identical deterministic metrics with zero LLM calls
        art_dir = Path(tmp) / "art_rep1"
        res_stub = {
            "parsed_json": parsed_json,
            "detected_sections": {"sections": mindmap["sections"]},
            "expected_sections": mindmap["sections"],
            "mindmap": mindmap,
            "llm_calls": calls,
            "model": "llama3.2:3b",
            "config_hash": "abc123",
        }
        save_rep_artifacts(art_dir, pdf_path, res_stub, parse_ms=parse_ms, page_count=2)
        m_run1, _, _ = evaluate_from_artifacts(art_dir)
        m_run2, _, _ = evaluate_from_artifacts(art_dir)
        assert m_run1 == m_run2, "eval --rerun must reproduce identical deterministic metrics"

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    run_checks()
