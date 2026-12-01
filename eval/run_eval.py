"""One-command CLI to evaluate MAPSY on PDFs, rerun eval from saved artifacts, or import NotebookLM exports."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from mapsy.parser import extract_elements, extract_elements_from_markdown, parse_pdf_markdown, parse_pdfs_batch
from mapsy.pipeline import config_hash, run_pipeline


def _valid_sections_text(mindmap: dict[str, Any] | None, elements: list[dict[str, Any]]) -> str:
    """Concatenate source text belonging to the page ranges of surviving valid sections."""
    if not mindmap:
        return ""
    pages: set[int] = set()
    for sec in mindmap.get("sections") or mindmap.get("topics") or []:
        pr = sec.get("page_range")
        if isinstance(pr, list) and len(pr) >= 2:
            pages.update(range(int(pr[0]), int(pr[1]) + 1))
        elif isinstance(pr, list) and len(pr) == 1:
            pages.add(int(pr[0]))
    if not pages:
        return ""
    return "\n".join(e["text"] for e in elements if e.get("text") and e.get("page") in pages)


def save_rep_artifacts(
    artifact_dir: Path,
    pdf_path: Path,
    res: dict[str, Any],
    parse_ms: float,
    page_count: int,
    reference_sections: list[dict[str, Any]] | None = None,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    max_chars: int = 12000,
    write_parsed: bool = True,
) -> None:
    """Persist generation artifacts to disk so evaluation can run offline with zero LLM calls."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = artifact_dir / "maps"
    maps_dir.mkdir(exist_ok=True)

    if write_parsed:
        (artifact_dir / "parsed.json").write_text(json.dumps(res["parsed_json"], ensure_ascii=False), encoding="utf-8")

    (artifact_dir / "detected_sections.json").write_text(
        json.dumps(res.get("detected_sections"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (artifact_dir / "expected_sections.json").write_text(
        json.dumps(res.get("expected_sections") or [], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if res.get("mindmap"):
        (maps_dir / "mindmap.json").write_text(json.dumps(res["mindmap"], ensure_ascii=False, indent=2), encoding="utf-8")
        for idx, sec in enumerate(res["mindmap"].get("sections") or [], 1):
            sid = str(sec.get("section_id") or f"s{idx}").replace("/", "_")
            (maps_dir / f"{idx:02d}_{sid}.json").write_text(json.dumps(sec, ensure_ascii=False, indent=2), encoding="utf-8")

    with (artifact_dir / "calls.jsonl").open("w", encoding="utf-8") as fh:
        for c in res["llm_calls"]:
            rec = dict(c)
            rec.setdefault("document", pdf_path.name)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "pdf_path": str(pdf_path.resolve()),
        "document": pdf_path.name,
        "parse_ms": parse_ms,
        "page_count": page_count,
        "max_chars": max_chars,
        "model": res["model"],
        "config_hash": res["config_hash"],
        "input_format": res.get("input_format", "json"),
        "input_cost_per_1m": input_cost_per_1m,
        "output_cost_per_1m": output_cost_per_1m,
        "reference_sections": reference_sections,
    }
    (artifact_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_from_artifacts(
    artifact_dir: Path,
    parsed_json_override: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute Layers 1-3 strictly from saved disk artifacts (ZERO LLM calls)."""
    meta = json.loads((artifact_dir / "meta.json").read_text(encoding="utf-8"))
    pdf_path = Path(meta["pdf_path"])
    doc_name = meta["document"]

    if parsed_json_override is not None:
        parsed_json = parsed_json_override
    else:
        parsed_json = json.loads((artifact_dir / "parsed.json").read_text(encoding="utf-8"))
    if meta.get("input_format") == "markdown" or parsed_json.get("format") == "markdown":
        elements = extract_elements_from_markdown(parsed_json.get("markdown", ""))
    else:
        elements = extract_elements(parsed_json)

    detected_sections = json.loads((artifact_dir / "detected_sections.json").read_text(encoding="utf-8"))
    expected_sections = json.loads((artifact_dir / "expected_sections.json").read_text(encoding="utf-8"))
    mm_file = artifact_dir / "maps" / "mindmap.json"
    mindmap = json.loads(mm_file.read_text(encoding="utf-8")) if mm_file.exists() else None

    calls = []
    calls_file = artifact_dir / "calls.jsonl"
    if calls_file.exists():
        for line in calls_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                calls.append(json.loads(line))

    l1 = (
        eval_stage1_parsing(pdf_path, parsed_json, elements)
        + eval_stage2_chapters(
            pdf_path,
            detected_sections,
            elements,
            context_budget_chars=meta.get("max_chars", 12000),
            reference_sections=meta.get("reference_sections"),
        )
        + eval_stage3_4_and_edges(pdf_path, mindmap, elements, expected_sections=expected_sections)
    )

    tree = mindmap_to_plain_tree(mindmap) if mindmap else []
    source_text = "\n".join(e["text"] for e in elements if e.get("text"))
    valid_source_text = _valid_sections_text(mindmap, elements)
    surviving_n = len((mindmap or {}).get("sections") or [])
    l2 = eval_layer2_tree(
        doc_name,
        tree,
        source_text,
        pdf_path=pdf_path,
        valid_source_text=valid_source_text,
        expected_section_count=len(expected_sections) or None,
        valid_section_count=surviving_n,
    )

    l3 = compute_layer3_from_calls(
        calls,
        doc_node_counts={doc_name: len(tree)},
        doc_parse_ms={doc_name: float(meta.get("parse_ms", 0.0))},
        doc_page_counts={doc_name: int(meta.get("page_count", 0))},
        input_cost_per_1m=meta.get("input_cost_per_1m"),
        output_cost_per_1m=meta.get("output_cost_per_1m"),
    )

    all_metrics = l1 + l2 + l3
    (artifact_dir / "metrics.json").write_text(
        json.dumps({"meta": meta, "metrics": all_metrics}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return all_metrics, calls, meta


def evaluate_mapsy(
    pdf_paths: list[Path],
    model: str,
    max_chars: int,
    document_set: str,
    notes: str,
    mark_best: bool,
    db_path: Path | None = None,
    artifacts_root: Path | None = None,
    input_format: str = "json",
) -> int:
    """Batch-parse PDFs, generate & persist artifacts, then evaluate from artifacts and write to SQLite."""
    conn = connect(db_path) if db_path else connect()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = (artifacts_root or Path("outputs/runs")) / f"run_{ts}_{input_format}_{model.replace(':', '_')}"

    if input_format == "markdown":
        parsed_batch = {}
        per_doc_parse_ms = 0.0
    else:
        parsed_batch, batch_parse_ms = parse_pdfs_batch(pdf_paths)
        per_doc_parse_ms = batch_parse_ms / max(len(pdf_paths), 1)

    all_metrics: list[dict[str, Any]] = []
    all_calls: list[dict[str, Any]] = []

    for pdf_path in pdf_paths:
        resolved = str(pdf_path.resolve())
        if input_format == "markdown":
            md_text, doc_parse_ms = parse_pdf_markdown(pdf_path)
            res = run_pipeline(
                pdf_path, model=model, max_chars=max_chars,
                parsed_markdown=md_text, parse_ms=doc_parse_ms, input_format="markdown",
            )
        else:
            parsed_json = parsed_batch.get(resolved, {})
            doc_parse_ms = per_doc_parse_ms
            res = run_pipeline(
                pdf_path, model=model, max_chars=max_chars,
                parsed_json=parsed_json, parse_ms=doc_parse_ms, input_format="json",
            )
        with fitz.open(resolved) as pdf:
            page_count = len(pdf)

        doc_dir = root / pdf_path.stem
        save_rep_artifacts(doc_dir, pdf_path, res, doc_parse_ms, page_count, max_chars=max_chars)
        m, c, _meta = evaluate_from_artifacts(doc_dir)
        all_metrics.extend(m)
        all_calls.extend(c)

    run_id = create_run(
        conn,
        system="Mapsy",
        config_hash=config_hash(model, max_chars, input_format=input_format),
        model_versions={"generator": model, "parser": f"opendataloader-pdf-{input_format}"},
        document_set=document_set,
        notes=notes,
        model=model,
        mode=input_format,
        artifact_dir=str(root.resolve()),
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
    p_run.add_argument("--max-chars", type=int, default=12000)
    p_run.add_argument("--doc-set", default="baseline")
    p_run.add_argument("--input-format", choices=["json", "markdown"], default="json")
    p_run.add_argument("--notes", default="")
    p_run.add_argument("--mark-best", action="store_true")

    p_rerun = sub.add_parser("rerun", help="Recompute metrics from saved artifacts with ZERO LLM calls")
    p_rerun.add_argument("artifact_dir", type=Path, help="Path to saved artifact directory (containing meta.json)")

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
        rid = evaluate_mapsy(
            pdfs, args.model, args.max_chars, args.doc_set, args.notes, args.mark_best, input_format=args.input_format
        )
        print(f"Evaluation complete: run_id={rid} ({len(pdfs)} PDFs)")
    elif args.cmd == "rerun":
        target = args.artifact_dir
        dirs = [target] if (target / "meta.json").exists() else sorted(p.parent for p in target.rglob("meta.json"))
        if not dirs:
            raise SystemExit(f"No meta.json found under {target}")
        for d in dirs:
            parsed_override = None
            if not (d / "parsed.json").exists():
                # Check parent benchmark root for parse_cache.json
                for anc in d.parents:
                    if (anc / "parse_cache.json").exists():
                        parsed_override = json.loads((anc / "parse_cache.json").read_text(encoding="utf-8"))
                        break
            metrics, _calls, meta = evaluate_from_artifacts(d, parsed_json_override=parsed_override)
            print(f"Re-evaluated {d} ({meta['document']}): {len(metrics)} metrics (0 LLM calls)")
    elif args.cmd == "import-nlm":
        rid = import_notebooklm(args.export_file, args.pdf_file, args.doc_set, args.notes)
        print(f"Imported NotebookLM run_id={rid}")


if __name__ == "__main__":
    main()
