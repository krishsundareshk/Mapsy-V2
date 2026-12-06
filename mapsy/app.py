"""FastAPI server for the MAPSY V2 Mind Map Website (SQLite Graph DB + V2 single-call pipeline)."""
from __future__ import annotations

import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mapsy.graph_db import connect_graph_db, delete_document, list_documents, load_document_graph
from mapsy.v2_runner import run_v2

app = FastAPI(title="MAPSY V2")
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_AUTO_SHUTDOWN = os.getenv("MAPSY_AUTO_SHUTDOWN") == "1"
_last_heartbeat = time.monotonic()
_seen_client = False
_shutdown_deadline: float | None = None


def _terminate_servers() -> None:
    eval_pid = os.getenv("MAPSY_EVAL_PID")
    if eval_pid and eval_pid.isdigit():
        try:
            os.kill(int(eval_pid), signal.SIGTERM)
        except OSError:
            pass
    os.kill(os.getpid(), signal.SIGTERM)


def _watchdog_loop() -> None:
    while True:
        time.sleep(1.0)
        now = time.monotonic()
        if _shutdown_deadline is not None and now >= _shutdown_deadline:
            _terminate_servers()
            return
        if _seen_client and (now - _last_heartbeat) > 20.0:
            _terminate_servers()
            return


if _AUTO_SHUTDOWN:
    threading.Thread(target=_watchdog_loop, daemon=True).start()


@app.post("/api/heartbeat")
def api_heartbeat() -> dict[str, bool]:
    global _last_heartbeat, _seen_client, _shutdown_deadline
    _last_heartbeat = time.monotonic()
    _seen_client = True
    _shutdown_deadline = None  # cancel pending shutdown (e.g. page refresh)
    return {"ok": True}


@app.post("/api/shutdown")
def api_shutdown() -> dict[str, bool]:
    global _shutdown_deadline
    if _AUTO_SHUTDOWN:
        # 3s grace window so a browser refresh cancels shutdown via /api/heartbeat
        _shutdown_deadline = time.monotonic() + 3.0
    return {"scheduled": _AUTO_SHUTDOWN}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/documents")
def api_list_documents() -> list[dict[str, Any]]:
    with connect_graph_db() as conn:
        return list_documents(conn)


@app.get("/api/documents/{doc_id}")
def api_get_document(doc_id: int) -> dict[str, Any]:
    with connect_graph_db() as conn:
        try:
            return load_document_graph(conn, doc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Document not found")


@app.delete("/api/documents/{doc_id}")
def api_delete_document(doc_id: int) -> dict[str, Any]:
    with connect_graph_db() as conn:
        ok = delete_document(conn, doc_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "doc_id": doc_id}


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    model: str = Form("qwen2.5:7b-instruct-q4_K_M"),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a .pdf file.")

    data = await file.read()
    safe_stem = Path(file.filename).stem
    with tempfile.TemporaryDirectory(prefix="mapsy_up_") as tmp_dir:
        pdf_path = Path(tmp_dir) / file.filename
        pdf_path.write_bytes(data)
        try:
            res = run_v2(
                pdf_path,
                model=model,
                html_out_dir=Path("results/rendered_maps") / safe_stem,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Pipeline failed: {type(exc).__name__}: {exc}")

    with connect_graph_db() as conn:
        doc = load_document_graph(conn, res["graph_doc_id"])

    return {
        "doc_id": res["graph_doc_id"],
        "eval_run_id": res["run_id"],
        "document": doc,
        "timings_ms": {
            "probe": res["ingest"]["timings_ms"]["probe"],
            "parse": res["ingest"]["timings_ms"]["parse"],
            "segment": res["seg"]["timings_ms"]["total"],
            "llm": round(res["llm_call"]["latency_ms"], 2),
        },
        "llm_call": {
            "model": res["llm_call"]["model"],
            "input_tokens": res["llm_call"]["input_tokens"],
            "output_tokens": res["llm_call"]["output_tokens"],
            "fallback_edge_rate": res["llm_call"].get("fallback_edge_rate", 0.0),
        },
    }
