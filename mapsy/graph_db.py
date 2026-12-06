"""Normalized SQLite graph database for MAPSY documents, sections, paragraphs, nodes, and edges."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_GRAPH_DB = Path(__file__).parent / "mapsy_graph.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    file_name TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    title TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    route_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paragraphs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    para_id TEXT NOT NULL,
    para_idx INTEGER NOT NULL,
    page INTEGER NOT NULL,
    elem_type TEXT NOT NULL,
    text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_id TEXT NOT NULL,
    title TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    is_boilerplate INTEGER NOT NULL DEFAULT 0,
    kev_boilerplate_prob REAL,
    global_role TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_db_id INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    label TEXT NOT NULL,
    parent_node_id TEXT,
    depth INTEGER NOT NULL DEFAULT 0,
    cited_paragraph_ids_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_db_id INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
    source_node_id TEXT NOT NULL,
    target_node_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    explanation TEXT NOT NULL,
    cited_paragraph_ids_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS cross_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    source_section_id TEXT NOT NULL,
    source_node_id TEXT NOT NULL,
    target_section_id TEXT NOT NULL,
    target_section_title TEXT NOT NULL,
    target_node_id TEXT NOT NULL,
    target_label TEXT NOT NULL,
    similarity REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paragraphs_doc ON paragraphs(doc_id, para_id);
CREATE INDEX IF NOT EXISTS idx_sections_doc ON sections(doc_id);
CREATE INDEX IF NOT EXISTS idx_nodes_sec ON nodes(section_db_id);
CREATE INDEX IF NOT EXISTS idx_edges_sec ON edges(section_db_id);
CREATE INDEX IF NOT EXISTS idx_xlinks_doc ON cross_links(doc_id, source_node_id);
"""


def connect_graph_db(db_path: str | Path = DEFAULT_GRAPH_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA)
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(sections)").fetchall()}
    if "global_role" not in existing:
        conn.execute("ALTER TABLE sections ADD COLUMN global_role TEXT DEFAULT ''")
    return conn


def save_document_graph(
    conn: sqlite3.Connection,
    ingest: dict[str, Any],
    mindmap: dict[str, Any],
    all_sections: list[dict[str, Any]] | None = None,
    cross_links: list[dict[str, Any]] | None = None,
) -> int:
    """Persist a full document (metadata, route, paragraphs, sections, nodes, edges) transactionally."""
    now = datetime.now(timezone.utc).isoformat()
    title = str(mindmap.get("title") or ingest["metadata"].get("title") or ingest["document"])
    cur = conn.execute(
        "INSERT INTO documents (created_at, file_name, pdf_path, title, metadata_json, route_json) VALUES (?, ?, ?, ?, ?, ?)",
        (
            now,
            ingest["document"],
            ingest["pdf_path"],
            title,
            json.dumps(ingest["metadata"], ensure_ascii=False),
            json.dumps(ingest["route"], ensure_ascii=False),
        ),
    )
    doc_id = int(cur.lastrowid)

    conn.executemany(
        "INSERT INTO paragraphs (doc_id, para_id, para_idx, page, elem_type, text) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (doc_id, e["id"], int(e.get("para_idx", i)), int(e["page"]), e["type"], e["text"])
            for i, e in enumerate(ingest["elements"])
        ],
    )

    # Index generated mindmap sections by section_id / title
    mm_by_sid = {str(s.get("section_id")): s for s in (mindmap.get("sections") or [])}
    sec_list = all_sections if all_sections is not None else (mindmap.get("sections") or [])
    strategy = str(ingest["route"].get("topic_strategy") or "unknown")

    for s in sec_list:
        sid = str(s.get("section_id"))
        pr = s.get("page_range") or [1, 1]
        p_start, p_end = int(pr[0]), int(pr[-1])
        is_boiler = 1 if s.get("is_boilerplate") else 0
        mm_sec = mm_by_sid.get(sid)
        global_role = str((mm_sec or {}).get("global_role") or "")
        scur = conn.execute(
            """INSERT INTO sections (doc_id, section_id, title, page_start, page_end, strategy, is_boilerplate, kev_boilerplate_prob, global_role)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (doc_id, sid, str(s.get("title", "Section")), p_start, p_end, strategy, is_boiler, s.get("kev_boilerplate_prob"), global_role),
        )
        sec_db_id = int(scur.lastrowid)

        if not mm_sec or is_boiler:
            continue

        conn.executemany(
            """INSERT INTO nodes (doc_id, section_db_id, node_id, label, parent_node_id, depth, cited_paragraph_ids_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    doc_id,
                    sec_db_id,
                    str(n["id"]),
                    str(n["label"]),
                    n.get("parent"),
                    int(n.get("depth") or 0),
                    json.dumps(n.get("cited_paragraph_ids") or []),
                )
                for n in (mm_sec.get("nodes") or [])
            ],
        )
        conn.executemany(
            """INSERT INTO edges (doc_id, section_db_id, source_node_id, target_node_id, relation, explanation, cited_paragraph_ids_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    doc_id,
                    sec_db_id,
                    str(e["source"]),
                    str(e["target"]),
                    str(e["relation"]),
                    str(e.get("explanation") or ""),
                    json.dumps(e.get("cited_paragraph_ids") or []),
                )
                for e in (mm_sec.get("edges") or [])
            ],
        )

    if cross_links:
        conn.executemany(
            """INSERT INTO cross_links
               (doc_id, source_section_id, source_node_id, target_section_id, target_section_title, target_node_id, target_label, similarity)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    doc_id,
                    xl["source_section_id"],
                    xl["source_node_id"],
                    xl["target_section_id"],
                    xl["target_section_title"],
                    xl["target_node_id"],
                    xl["target_label"],
                    float(xl["similarity"]),
                )
                for xl in cross_links
            ],
        )

    conn.commit()
    return doc_id


def load_document_graph(conn: sqlite3.Connection, doc_id: int) -> dict[str, Any]:
    """Read a complete document graph (metadata, route, paragraphs, sections with nodes & edges) from SQLite."""
    doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not doc:
        raise KeyError(f"Document id={doc_id} not found in graph DB")

    paras = {
        r["para_id"]: {"id": r["para_id"], "para_idx": r["para_idx"], "page": r["page"], "type": r["elem_type"], "text": r["text"]}
        for r in conn.execute("SELECT * FROM paragraphs WHERE doc_id = ? ORDER BY para_idx", (doc_id,)).fetchall()
    }
    sections_out = []
    for s in conn.execute("SELECT * FROM sections WHERE doc_id = ? ORDER BY id", (doc_id,)).fetchall():
        nodes = [
            {
                "id": n["node_id"],
                "label": n["label"],
                "parent": n["parent_node_id"],
                "depth": n["depth"],
                "cited_paragraph_ids": json.loads(n["cited_paragraph_ids_json"]),
            }
            for n in conn.execute("SELECT * FROM nodes WHERE section_db_id = ? ORDER BY id", (s["id"],)).fetchall()
        ]
        edges = [
            {
                "source": e["source_node_id"],
                "target": e["target_node_id"],
                "relation": e["relation"],
                "explanation": e["explanation"],
                "cited_paragraph_ids": json.loads(e["cited_paragraph_ids_json"]),
            }
            for e in conn.execute("SELECT * FROM edges WHERE section_db_id = ? ORDER BY id", (s["id"],)).fetchall()
        ]
        sections_out.append({
            "section_db_id": s["id"],
            "section_id": s["section_id"],
            "title": s["title"],
            "page_range": [s["page_start"], s["page_end"]],
            "strategy": s["strategy"],
            "is_boilerplate": bool(s["is_boilerplate"]),
            "kev_boilerplate_prob": s["kev_boilerplate_prob"],
            "global_role": s["global_role"] or "",
            "nodes": nodes,
            "edges": edges,
        })

    cross_links_out = [
        dict(r) for r in conn.execute("SELECT * FROM cross_links WHERE doc_id = ? ORDER BY similarity DESC", (doc_id,)).fetchall()
    ]

    return {
        "doc_id": doc["id"],
        "file_name": doc["file_name"],
        "title": doc["title"],
        "created_at": doc["created_at"],
        "metadata": json.loads(doc["metadata_json"]),
        "route": json.loads(doc["route_json"]),
        "paragraphs": paras,
        "sections": sections_out,
        "cross_links": cross_links_out,
    }


def list_documents(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """List all persisted documents in the graph DB (most recent first)."""
    rows = conn.execute(
        """SELECT d.id, d.created_at, d.file_name, d.title, d.route_json,
                  (SELECT COUNT(*) FROM sections s WHERE s.doc_id = d.id AND s.is_boilerplate = 0) AS section_count,
                  (SELECT COUNT(*) FROM nodes n WHERE n.doc_id = d.id) AS node_count,
                  (SELECT COUNT(*) FROM edges e WHERE e.doc_id = d.id) AS edge_count
           FROM documents d ORDER BY d.id DESC"""
    ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["route"] = json.loads(item.pop("route_json") or "{}")
        out.append(item)
    return out


def delete_document(conn: sqlite3.Connection, doc_id: int) -> bool:
    cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    return cur.rowcount > 0
