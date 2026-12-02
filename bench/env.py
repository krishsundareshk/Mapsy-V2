"""Environment snapshots, config lock hashing/verification, and algorithmic frozen sections."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import httpx

from mapsy.llm import DEFAULT_CTX_LIMIT, DETECT_SECTIONS_PROMPT, OLLAMA_URL, SECTION_MINDMAP_PROMPT

_EXCLUDE_RE = re.compile(r"\b(references|bibliography|acknowledg(e)?ments?)\b", re.IGNORECASE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def ollama_version() -> str:
    try:
        return subprocess.check_output(["ollama", "--version"], text=True).strip()
    except Exception:
        return "unknown"


def gpu_cpu_snapshot() -> dict[str, Any]:
    snap: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
        snap["gpu"] = out
    except Exception:
        snap["gpu"] = None
    return snap


def env_snapshot() -> dict[str, Any]:
    pkgs = {}
    for p in ("opendataloader-pdf", "pymupdf", "httpx", "pydantic", "fastapi", "pyyaml"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except Exception:
            pkgs[p] = None
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ollama_version": ollama_version(),
        "packages": pkgs,
        "hardware": gpu_cpu_snapshot(),
    }


def current_lock_payload(pdf_path: Path, reps: int, max_chars: int = 12000, num_ctx: int = DEFAULT_CTX_LIMIT) -> dict[str, Any]:
    return {
        "pipeline_git_sha": git_sha(),
        "prompt_hashes": {
            "detect_sections": sha256_str(DETECT_SECTIONS_PROMPT),
            "section_mindmap": sha256_str(SECTION_MINDMAP_PROMPT),
        },
        "temperatures": {"detect": 0.1, "map": 0.2},
        "num_predict": {"detect": 1024, "map": 2500},
        "num_ctx": num_ctx,
        "max_chars": max_chars,
        "timeout_s": {"detect": 120.0, "map": 180.0},
        "reps": reps,
        "pdf_path": str(pdf_path.resolve()),
        "pdf_sha256": sha256_bytes(pdf_path.read_bytes()),
    }


def build_frozen_sections(pdf_path: Path, elements: list[dict[str, Any]]) -> dict[str, Any]:
    """Algorithmic-only frozen sections: PyMuPDF get_toc() if present, else extractor headings."""
    with fitz.open(str(pdf_path)) as pdf:
        num_pages = len(pdf)
        toc = pdf.get_toc()

    sections: list[dict[str, Any]] = []
    source = "pymupdf_toc"

    top_toc = [(title.strip(), int(page)) for lvl, title, page in toc if lvl == 1 and title.strip()]
    if top_toc:
        for i, (title, start_p) in enumerate(top_toc):
            if _EXCLUDE_RE.search(title):
                continue
            next_p = top_toc[i + 1][1] if i + 1 < len(top_toc) else num_pages
            sections.append({"section_id": f"f{len(sections) + 1}", "title": title, "page_range": [start_p, max(start_p, next_p)]})
    else:
        source = "extractor_headings"
        headings = [
            (e["text"].strip(), int(e["page"]))
            for e in elements
            if e.get("text") and ("heading" in e["type"] or "title" in e["type"])
        ]
        for i, (title, start_p) in enumerate(headings):
            if _EXCLUDE_RE.search(title):
                continue
            next_p = headings[i + 1][1] if i + 1 < len(headings) else num_pages
            sections.append({"section_id": f"f{len(sections) + 1}", "title": title, "page_range": [start_p, max(start_p, next_p)]})

    return {"source": source, "pdf": pdf_path.name, "num_pages": num_pages, "sections": sections}


def ollama_installed_models() -> dict[str, dict[str, Any]]:
    try:
        data = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10.0).json()
        return {m["name"]: m for m in data.get("models") or []}
    except Exception:
        return {}


def verify_lock(bench_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    lock_file = bench_dir / "benchmark.lock.json"
    if not lock_file.exists():
        raise SystemExit(f"Benchmark not initialized: missing {lock_file}. Run `bench init` first.")
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    expected = lock["config"]
    current = current_lock_payload(
        Path(expected["pdf_path"]),
        reps=int(expected["reps"]),
        max_chars=int(expected["max_chars"]),
        num_ctx=int(expected["num_ctx"]),
    )
    mismatches = [k for k in expected if expected[k] != current.get(k)]
    if mismatches:
        details = "\n".join(f"  - {k}: locked={expected[k]} vs current={current.get(k)}" for k in mismatches)
        raise SystemExit(f"LOCK MISMATCH — refusing to run under '{bench_dir.name}':\n{details}")
    return lock, expected
