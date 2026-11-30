"""FastAPI server for the MAPSY baseline mind map generator."""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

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
