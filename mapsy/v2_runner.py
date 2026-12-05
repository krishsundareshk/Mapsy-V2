"""End-to-end V2 runner: PyMuPDF -> Kev-0.8B Router -> opendataloader Markdown -> Concept-Graph -> 1 LLM Call -> SQLite Graph DB -> HTML Pages + 3-Layer Eval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.db import connect, create_run, insert_llm_calls, insert_metrics
from eval.layer1 import eval_stage1_parsing, eval_stage2_chapters, eval_stage3_4_and_edges
from eval.layer2 import eval_layer2_tree, mindmap_to_plain_tree
from eval.layer3 import compute_layer3_from_calls
from mapsy.graph_db import DEFAULT_GRAPH_DB, connect_graph_db, save_document_graph
from mapsy.ingest import ingest_document
from mapsy.orchestrator import orchestrate_single_llm_call
from mapsy.renderer import render_document_html_pages
from mapsy.router_kev import DEFAULT_KEV_URL
from mapsy.segmenter import compute_cross_links, segment_and_build_skeleton


def run_v2(
    pdf_path: str | Path,
    model: str = "qwen2.5:7b-instruct-q4_K_M",
    kev_url: str = DEFAULT_KEV_URL,
    html_out_dir: str | Path | None = None,
    graph_db_path: str | Path = DEFAULT_GRAPH_DB,
) -> dict[str, Any]:
    p = Path(pdf_path).resolve()
    print(f"[1/5] Ingesting {p.name} (PyMuPDF metadata -> Kev-0.8B router -> opendataloader Markdown)...", flush=True)
    ingest = ingest_document(p, kev_url=kev_url)
    print(
        f"      Kev-0.8B route: case={ingest['route']['doc_case']}, parse={ingest['route']['parse_mode']}, "
        f"strategy={ingest['route']['topic_strategy']} ({ingest['route']['kev_latency_ms']}ms)",
        flush=True,
    )

    print("[2/5] Running Stage 2 segmentation + Kev-0.8B boilerplate gate + Concept-Graph skeleton...", flush=True)
    seg = segment_and_build_skeleton(ingest, kev_url=kev_url)
    kept_n = len(seg["skeletons"])
    boiler_n = sum(1 for s in seg["all_sections"] if s["is_boilerplate"])
    print(f"      Detected {len(seg['all_sections'])} sections -> kept {kept_n}, filtered {boiler_n} boilerplate", flush=True)

    doc_title = ingest["metadata"].get("title") or p.stem
    print(f"[3/5] Running SINGLE LLM orchestrator call ({model}) across {kept_n} sections...", flush=True)
    mindmap, llm_call = orchestrate_single_llm_call(doc_title, seg["skeletons"], model=model)
    llm_call["document"] = p.name
    print(
        f"      LLM call: in={llm_call['input_tokens']} out={llm_call['output_tokens']} "
        f"latency={llm_call['latency_ms']:.0f}ms valid={llm_call['output_valid']} "
        f"fin={llm_call['finish_reason']} fallback_edges={llm_call.get('fallback_edges', 0)}/{llm_call.get('total_edges', 0)}",
        flush=True,
    )

    cross_links = compute_cross_links(mindmap)
    print(f"[4/5] Writing graph + {len(cross_links)} global cross-links to SQLite DB & rendering HTML pages...", flush=True)
    with connect_graph_db(graph_db_path) as gconn:
        doc_id = save_document_graph(gconn, ingest, mindmap, all_sections=seg["all_sections"], cross_links=cross_links)
    out_dir = Path(html_out_dir) if html_out_dir else (Path("results/rendered_maps") / p.stem)
    html_files = render_document_html_pages(doc_id, out_dir, db_path=graph_db_path)

    print("[5/5] Computing 3-Layer Evaluation metrics & logging to eval/eval.db...", flush=True)
    elements = ingest["elements"]
    parsed_stub = {"format": "markdown", "markdown": ingest["markdown"]}
    kept_sections_meta = [s for s in seg["all_sections"] if not s["is_boilerplate"]]

    l1 = (
        eval_stage1_parsing(p, parsed_stub, elements)
        + eval_stage2_chapters(p, kept_sections_meta, elements)
        + eval_stage3_4_and_edges(p, mindmap, elements, expected_sections=kept_sections_meta)
    )
    l1.append({
        "document": p.name, "layer": 1, "stage": "edge_quality", "scope": "edge",
        "name": "fallback_edge_rate", "direction": "lower", "tier": "core",
        "needs_reference": False, "role": "gate", "value": llm_call.get("fallback_edge_rate", 0.0), "meta": {},
    })
    tree = mindmap_to_plain_tree(mindmap)
    source_text = "\n".join(e["text"] for e in elements if e.get("text"))
    l2 = eval_layer2_tree(
        p.name,
        tree,
        source_text,
        pdf_path=p,
        expected_section_count=len(kept_sections_meta) or None,
        valid_section_count=len(mindmap.get("sections") or []),
    )
    l3 = compute_layer3_from_calls(
        [llm_call],
        doc_node_counts={p.name: len(tree)},
        doc_parse_ms={p.name: ingest["timings_ms"]["parse"]},
        doc_page_counts={p.name: ingest["metadata"]["page_count"]},
    )
    all_metrics = l1 + l2 + l3

    with connect() as econn:
        run_id = create_run(
            econn,
            system="Mapsy-V2",
            config_hash="v2_kev_concept_1call",
            model_versions={"router": "jaredpalmer/kev-0.8b", "generator": model, "parser": f"opendataloader-md-{ingest['route']['parse_mode']}"},
            document_set="v2_dev",
            notes=f"V2 Kev-0.8B router + Concept-Graph + 1-call orchestrator ({p.name})",
            model=model,
            mode="v2_single_call",
            artifact_dir=str(out_dir.resolve()),
        )
        insert_llm_calls(econn, run_id, [llm_call])
        insert_metrics(econn, run_id, all_metrics)

    # Save metrics snapshot beside rendered HTML
    (out_dir / "v2_summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "graph_doc_id": doc_id,
                "route": ingest["route"],
                "sections": seg["all_sections"],
                "llm_call": {k: v for k, v in llm_call.items() if k != "raw_response"},
                "timings_ms": {"ingest": ingest["timings_ms"], "segment": seg["timings_ms"], "llm": round(llm_call["latency_ms"], 2)},
                "html_files": [str(f) for f in html_files],
                "metrics": {m["name"]: m["value"] for m in all_metrics},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {"run_id": run_id, "graph_doc_id": doc_id, "html_files": html_files, "metrics": all_metrics, "ingest": ingest, "seg": seg, "llm_call": llm_call}


def main() -> None:
    parser = argparse.ArgumentParser(description="MAPSY V2 end-to-end runner")
    parser.add_argument("pdf", type=Path, default=Path("data/attention.pdf"), nargs="?")
    parser.add_argument("--model", default="qwen2.5:7b-instruct-q4_K_M")
    parser.add_argument("--kev-url", default=DEFAULT_KEV_URL)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    res = run_v2(args.pdf, model=args.model, kev_url=args.kev_url, html_out_dir=args.out_dir)
    print(f"\nDone! eval run_id={res['run_id']}, graph_doc_id={res['graph_doc_id']}, rendered {len(res['html_files'])} HTML pages.")


if __name__ == "__main__":
    main()
