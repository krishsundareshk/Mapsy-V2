"""One-command CLI to evaluate MAPSY on PDFs or import NotebookLM exports into eval.db."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import fitz  # PyMuPDF

from eval.db import connect, create_run, insert_llm_calls, insert_metrics, set_previous_best
from eval.layer1 import eval_stage1_parsing, eval_stage2_chapters, eval_stage3_4_and_edges
from eval.layer2 import (
    eval_layer2_tree,
    mindmap_to_plain_tree,
    parse_notebooklm_json,
    parse_notebooklm_markdown,
    parse_notebooklm_opml,
)
from eval.layer3 import compute_layer3_from_calls
from mapsy.llm import DEFAULT_MODEL
from mapsy.parser import parse_pdfs_batch
from mapsy.pipeline import config_hash, run_pipeline


def evaluate_mapsy(
    pdf_paths: list[Path],
    model: str,
    max_chars: int,
    document_set: str,
    notes: str,
    mark_best: bool,
    db_path: Path | None = None,
) -> int:
    """Batch-parse PDFs, run single-call baseline, compute Layers 1-3, write to SQLite."""
    conn = connect(db_path) if db_path else connect()
    run_id = create_run(
        conn,
        system="Mapsy",
        config_hash=config_hash(model, max_chars),
        model_versions={"generator": model, "parser": "opendataloader-pdf-local"},
        document_set=document_set,
        notes=notes,
    )

    # Batch parse all PDFs in one JVM invocation
    parsed_batch, batch_parse_ms = parse_pdfs_batch(pdf_paths)
    per_doc_parse_ms = batch_parse_ms / max(len(pdf_paths), 1)

    all_metrics = []
    all_calls = []
    doc_node_counts: dict[str, int] = {}
    doc_parse_ms: dict[str, float] = {}
    doc_page_counts: dict[str, int] = {}

    for pdf_path in pdf_paths:
        resolved = str(pdf_path.resolve())
        parsed_json = parsed_batch.get(resolved, {})
        res = run_pipeline(pdf_path, model=model, max_chars=max_chars, parsed_json=parsed_json, parse_ms=per_doc_parse_ms)

        doc_name = pdf_path.name
        doc_parse_ms[doc_name] = per_doc_parse_ms
        with fitz.open(resolved) as pdf:
            doc_page_counts[doc_name] = len(pdf)

        # Layer 1
        all_metrics.extend(eval_stage1_parsing(pdf_path, parsed_json, res["elements"]))
        all_metrics.extend(eval_stage2_chapters(pdf_path, res["mindmap"], res["elements"], context_budget_chars=max_chars))
        all_metrics.extend(eval_stage3_4_and_edges(pdf_path, res["mindmap"], res["elements"]))

        # Layer 2
        tree = mindmap_to_plain_tree(res["mindmap"]) if res["mindmap"] else []
        doc_node_counts[doc_name] = len(tree)
        source_text = "\n".join(e["text"] for e in res["elements"] if e.get("text"))
        all_metrics.extend(eval_layer2_tree(doc_name, tree, source_text, pdf_path=pdf_path))

        # LLM calls
        for c in res["llm_calls"]:
            c_rec = dict(c)
            c_rec["document"] = doc_name
            all_calls.append(c_rec)

    # Layer 3 (derived from llm_calls)
    all_metrics.extend(
        compute_layer3_from_calls(
            all_calls,
            doc_node_counts=doc_node_counts,
            doc_parse_ms=doc_parse_ms,
            doc_page_counts=doc_page_counts,
        )
    )

    insert_llm_calls(conn, run_id, all_calls)
    insert_metrics(conn, run_id, all_metrics)
    if mark_best:
        set_previous_best(conn, run_id)
    conn.close()
    return run_id


def import_notebooklm(
    export_path: Path,
    pdf_path: Path,
    document_set: str,
    notes: str,
    db_path: Path | None = None,
) -> int:
    """Import a NotebookLM export (.md, .opml/.xml, .json) and compute Layer 2 metrics."""
    raw = export_path.read_text(encoding="utf-8")
    ext = export_path.suffix.lower()
    if ext == ".md":
        tree = parse_notebooklm_markdown(raw)
    elif ext in {".opml", ".xml", ".mm"}:
        tree = parse_notebooklm_opml(raw)
    elif ext == ".json":
        tree = parse_notebooklm_json(json.loads(raw))
    else:
        raise ValueError(f"Unsupported NotebookLM export format: {ext}")

    with fitz.open(str(pdf_path)) as pdf:
        source_text = "\n".join(page.get_text("text") for page in pdf)

    conn = connect(db_path) if db_path else connect()
    run_id = create_run(
        conn,
        system="NotebookLM",
        config_hash="notebooklm_export",
        model_versions={"system": "NotebookLM"},
        document_set=document_set,
        notes=notes or f"Imported {export_path.name}",
    )
    metrics = eval_layer2_tree(pdf_path.name, tree, source_text, pdf_path=pdf_path)
    insert_metrics(conn, run_id, metrics)
    conn.close()
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="MAPSY 3-layer evaluation runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Evaluate MAPSY on a PDF or directory of PDFs")
    p_run.add_argument("target", type=Path, help="PDF file or directory containing PDFs")
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--max-chars", type=int, default=18000)
    p_run.add_argument("--doc-set", default="baseline")
    p_run.add_argument("--notes", default="")
    p_run.add_argument("--mark-best", action="store_true")

    p_nlm = sub.add_parser("import-nlm", help="Import NotebookLM export (.md/.opml/.xml/.json) for Layer 2")
    p_nlm.add_argument("export_file", type=Path)
    p_nlm.add_argument("pdf_file", type=Path)
    p_nlm.add_argument("--doc-set", default="baseline")
    p_nlm.add_argument("--notes", default="")

    args = parser.parse_args()
    if args.cmd == "run":
        pdfs = sorted(args.target.glob("*.pdf")) if args.target.is_dir() else [args.target]
        if not pdfs:
            raise SystemExit(f"No PDFs found at {args.target}")
        rid = evaluate_mapsy(pdfs, args.model, args.max_chars, args.doc_set, args.notes, args.mark_best)
        print(f"Evaluation complete: run_id={rid} ({len(pdfs)} PDFs)")
    elif args.cmd == "import-nlm":
        rid = import_notebooklm(args.export_file, args.pdf_file, args.doc_set, args.notes)
        print(f"Imported NotebookLM run_id={rid}")


if __name__ == "__main__":
    main()
