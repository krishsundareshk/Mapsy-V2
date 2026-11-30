"""FastAPI server for the MAPSY 3-Layer Evaluation Dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from eval.db import (
    compare_to_previous_best,
    connect,
    create_run,
    get_run_llm_calls,
    get_run_metrics,
    insert_metrics,
    list_runs,
    set_previous_best,
)
from eval.layer2 import paired_comparison

app = FastAPI(title="MAPSY Evaluation Dashboard")
STATIC_DIR = Path(__file__).parent / "static"


class LogRunPayload(BaseModel):
    system: str = "Mapsy"
    config_hash: str = "manual"
    model_versions: str = "{}"
    document_set: str = "baseline"
    notes: str = ""
    metrics: list[dict[str, Any]] = []


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/runs")
def api_list_runs() -> list[dict[str, Any]]:
    with connect() as conn:
        return list_runs(conn)


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: int) -> dict[str, Any]:
    with connect() as conn:
        runs = [r for r in list_runs(conn) if r["id"] == run_id]
        if not runs:
            raise HTTPException(status_code=404, detail="Run not found")
        return {
            "run": runs[0],
            "metrics": get_run_metrics(conn, run_id),
            "llm_calls": get_run_llm_calls(conn, run_id),
            "vs_previous_best": compare_to_previous_best(conn, run_id),
        }


@app.post("/api/runs/{run_id}/mark-best")
def api_mark_best(run_id: int) -> dict[str, Any]:
    with connect() as conn:
        set_previous_best(conn, run_id)
    return {"ok": True, "run_id": run_id}


@app.get("/api/compare")
def api_compare(run_a: int, run_b: int) -> dict[str, Any]:
    with connect() as conn:
        ma = get_run_metrics(conn, run_a)
        mb = get_run_metrics(conn, run_b)
        return {"run_a": run_a, "run_b": run_b, "paired": paired_comparison(ma, mb)}


@app.post("/api/log-run")
def api_log_run(payload: LogRunPayload) -> dict[str, Any]:
    with connect() as conn:
        rid = create_run(
            conn,
            system=payload.system,
            config_hash=payload.config_hash,
            model_versions=payload.model_versions,
            document_set=payload.document_set,
            notes=payload.notes,
        )
        if payload.metrics:
            insert_metrics(conn, rid, payload.metrics)
    return {"run_id": rid}
