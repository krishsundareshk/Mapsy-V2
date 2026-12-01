"""FastAPI server for the MAPSY baseline mind map generator."""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import fitz

from eval.db import connect, create_run, insert_llm_calls, insert_metrics
from eval.layer1 import eval_stage1_parsing, eval_stage2_chapters, eval_stage3_4_and_edges
from eval.layer2 import eval_layer2_tree, mindmap_to_plain_tree
from eval.layer3 import compute_layer3_from_calls
from mapsy.llm import DEFAULT_MODEL
from mapsy.pipeline import run_pipeline

app = FastAPI(title="MAPSY Baseline")
STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
    max_chars: int = Form(18000),
) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    data = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        result = run_pipeline(tmp.name, model=model, max_chars=max_chars)
        with fitz.open(tmp.name) as pdf:
            page_count = len(pdf)

        # Log run + Layer 1-3 metrics to eval/eval.db so the dashboard updates automatically
        doc_name = file.filename
        l1 = (
            eval_stage1_parsing(tmp.name, result["parsed_json"], result["elements"])
            + eval_stage2_chapters(tmp.name, result["detected_sections"], result["elements"], context_budget_chars=max_chars)
            + eval_stage3_4_and_edges(tmp.name, result["mindmap"], result["elements"], expected_sections=result["expected_sections"])
        )
        tree = mindmap_to_plain_tree(result["mindmap"]) if result["mindmap"] else []
        source_text = "\n".join(e["text"] for e in result["elements"] if e.get("text"))
        l2 = eval_layer2_tree(doc_name, tree, source_text, pdf_path=tmp.name)
        calls = [{**c, "document": doc_name} for c in result["llm_calls"]]
        l3 = compute_layer3_from_calls(
            calls,
            doc_node_counts={doc_name: len(tree)},
            doc_parse_ms={doc_name: result["timings_ms"]["parse"]},
            doc_page_counts={doc_name: page_count},
        )
        for m in l1:
            m["document"] = doc_name
        with connect() as conn:
            rid = create_run(
                conn,
                system="Mapsy",
                config_hash=result["config_hash"],
                model_versions={"generator": model, "parser": "opendataloader-pdf-local"},
                document_set="ui_upload",
                notes=f"Uploaded {doc_name}",
            )
            insert_llm_calls(conn, rid, calls)
            insert_metrics(conn, rid, l1 + l2 + l3)

    if not result["mindmap"]:
        err = result["llm_calls"][-1].get("error") or "LLM returned invalid JSON"
        raise HTTPException(status_code=502, detail=f"Generation failed: {err}")

    mm = result["mindmap"]
    sections = mm.get("sections") or mm.get("topics") or []
    mm["sections"] = sections
    mm["topics"] = sections  # keep legacy key populated for any cached browser tab

    return {
        "document": file.filename,
        "mindmap": mm,
        "elements": {e["id"]: e for e in result["elements"]},
        "timings_ms": result["timings_ms"],
        "llm_call": result["llm_calls"][-1],
        "llm_calls": result["llm_calls"],
    }
