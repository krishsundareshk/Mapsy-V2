"""SQLite storage for MAPSY 3-layer evaluation framework."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).parent / "eval.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    system TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    model_versions TEXT NOT NULL,
    document_set TEXT NOT NULL,
    notes TEXT DEFAULT '',
    is_previous_best INTEGER DEFAULT 0,
    benchmark_id TEXT,
    model TEXT,
    mode TEXT,
    rep INTEGER,
    artifact_dir TEXT
);

CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    document TEXT NOT NULL,
    layer INTEGER NOT NULL,
    stage TEXT NOT NULL,
    scope TEXT NOT NULL,
    name TEXT NOT NULL,
    direction TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'core',
    needs_reference INTEGER NOT NULL DEFAULT 0,
    role TEXT NOT NULL DEFAULT 'target',
    value REAL,
    node_count INTEGER,
    relative_only INTEGER NOT NULL DEFAULT 0,
    meta_json TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    document TEXT NOT NULL,
    chapter TEXT NOT NULL DEFAULT 'all',
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    finish_reason TEXT NOT NULL DEFAULT 'unknown',
    attempt_number INTEGER NOT NULL DEFAULT 1,
    output_valid INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    parse_error TEXT,
    raw_response TEXT,
    context_limit INTEGER NOT NULL DEFAULT 8192,
    created_at TEXT NOT NULL
);
"""


def _ensure_columns(conn: sqlite3.Connection) -> None:
    migrations = {
        "runs": [
            ("benchmark_id", "TEXT"),
            ("model", "TEXT"),
            ("mode", "TEXT"),
            ("rep", "INTEGER"),
            ("artifact_dir", "TEXT"),
        ],
        "llm_calls": [
            ("parse_error", "TEXT"),
            ("raw_response", "TEXT"),
        ],
    }
    for table, cols in migrations.items():
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col, ctype in cols:
            if col not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ctype}")


def connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA)
    _ensure_columns(conn)
    return conn


def create_run(
    conn: sqlite3.Connection,
    system: str,
    config_hash: str,
    model_versions: dict[str, Any] | str,
    document_set: str,
    notes: str = "",
    benchmark_id: str | None = None,
    model: str | None = None,
    mode: str | None = None,
    rep: int | None = None,
    artifact_dir: str | None = None,
) -> int:
    mv = json.dumps(model_versions) if isinstance(model_versions, dict) else str(model_versions)
    now = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        """INSERT INTO runs
        (created_at, system, config_hash, model_versions, document_set, notes, benchmark_id, model, mode, rep, artifact_dir)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (now, system, config_hash, mv, document_set, notes, benchmark_id, model, mode, rep, artifact_dir),
    )
    conn.commit()
    return int(cur.lastrowid)


def set_previous_best(conn: sqlite3.Connection, run_id: int) -> None:
    row = conn.execute("SELECT system FROM runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        return
    conn.execute("UPDATE runs SET is_previous_best = 0 WHERE system = ?", (row["system"],))
    conn.execute("UPDATE runs SET is_previous_best = 1 WHERE id = ?", (run_id,))
    conn.commit()


def insert_metrics(conn: sqlite3.Connection, run_id: int, records: list[dict[str, Any]]) -> None:
    rows = [
        (
            run_id,
            r["document"],
            int(r["layer"]),
            r["stage"],
            r["scope"],
            r["name"],
            r["direction"],
            r.get("tier", "core"),
            int(bool(r.get("needs_reference", False))),
            r.get("role", "target"),
            r.get("value"),
            r.get("node_count"),
            int(bool(r.get("relative_only", False))),
            json.dumps(r.get("meta", {})),
        )
        for r in records
    ]
    conn.executemany(
        """INSERT INTO metrics
        (run_id, document, layer, stage, scope, name, direction, tier, needs_reference, role, value, node_count, relative_only, meta_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()


def insert_llm_calls(conn: sqlite3.Connection, run_id: int, calls: list[dict[str, Any]]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        (
            run_id,
            c["document"],
            c.get("chapter", "all"),
            c.get("stage", "generation"),
            c.get("model", "unknown"),
            int(c.get("input_tokens", 0)),
            int(c.get("output_tokens", 0)),
            float(c.get("latency_ms", 0.0)),
            str(c.get("finish_reason", "unknown")),
            int(c.get("attempt_number", 1)),
            int(bool(c.get("output_valid", False))),
            c.get("error"),
            c.get("parse_error"),
            c.get("raw_response"),
            int(c.get("context_limit", 8192)),
            c.get("created_at", now),
        )
        for c in calls
    ]
    conn.executemany(
        """INSERT INTO llm_calls
        (run_id, document, chapter, stage, model, input_tokens, output_tokens, latency_ms, finish_reason, attempt_number, output_valid, error, parse_error, raw_response, context_limit, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()


def list_runs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def get_run_metrics(conn: sqlite3.Connection, run_id: int) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM metrics WHERE run_id = ? ORDER BY layer, stage, name", (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
        d["needs_reference"] = bool(d["needs_reference"])
        d["relative_only"] = bool(d["relative_only"])
        out.append(d)
    return out


def get_run_llm_calls(conn: sqlite3.Connection, run_id: int) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM llm_calls WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["output_valid"] = bool(d["output_valid"])
        out.append(d)
    return out


def compare_to_previous_best(conn: sqlite3.Connection, run_id: int) -> dict[str, Any]:
    """Compare mean metric values of run_id against the marked previous_best run for the same system."""
    run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if not run:
        return {"previous_best_id": None, "diffs": []}
    prev = conn.execute(
        "SELECT id FROM runs WHERE system = ? AND is_previous_best = 1 AND id != ? ORDER BY id DESC LIMIT 1",
        (run["system"], run_id),
    ).fetchone()
    if not prev:
        return {"previous_best_id": None, "diffs": []}

    def agg(rid: int) -> dict[tuple[int, str, str], dict[str, Any]]:
        rows = conn.execute(
            """SELECT layer, stage, name, direction, role, relative_only, AVG(value) AS avg_val
               FROM metrics WHERE run_id = ? AND value IS NOT NULL
               GROUP BY layer, stage, name""",
            (rid,),
        ).fetchall()
        return {(r["layer"], r["stage"], r["name"]): dict(r) for r in rows}

    cur_m = agg(run_id)
    prev_m = agg(prev["id"])
    diffs = []
    for key, c in cur_m.items():
        if key not in prev_m:
            continue
        p = prev_m[key]
        delta = c["avg_val"] - p["avg_val"]
        no_worse = (delta >= -1e-9) if c["direction"] == "higher" else (delta <= 1e-9)
        diffs.append(
            {
                "layer": c["layer"],
                "stage": c["stage"],
                "name": c["name"],
                "direction": c["direction"],
                "role": c["role"],
                "relative_only": bool(c["relative_only"]),
                "current": round(c["avg_val"], 4),
                "previous_best": round(p["avg_val"], 4),
                "delta": round(delta, 4),
                "no_worse": no_worse,
            }
        )
    return {"previous_best_id": prev["id"], "diffs": diffs}
