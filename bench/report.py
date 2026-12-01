"""Offline benchmark report generator (reads ONLY stored artifacts; zero LLM calls)."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

# Ordered metrics to include in summary.csv and report.md
SUMMARY_METRICS = [
    # Reliability
    ("first_attempt_schema_valid_rate", "higher"),
    ("section_survival_rate", "higher"),
    ("truncation_rate", "lower"),
    ("fail_length_rate", "lower"),
    ("fail_json_error_rate", "lower"),
    ("timeout_rate", "lower"),
    ("fail_other_rate", "lower"),
    ("wasted_tokens_share", "lower"),
    ("wasted_time_share", "lower"),
    # Quality (paper-level)
    ("keyphrase_recall_top30", "higher"),
    ("section_coverage", "higher"),
    ("term_grounding_flag_rate", "lower"),
    ("retrieval_support_mean", "higher"),
    ("edge_relation_vocab_rate", "higher"),
    ("edge_citation_valid_rate", "higher"),
    ("edge_endpoint_mention_rate", "higher"),
    ("edge_ids_exist_rate", "higher"),
    ("duplicate_label_rate", "lower"),
    ("branching_3_to_7_share", "higher"),
    ("requested_max_depth", "lower"),
    ("max_depth", "lower"),
    ("node_count", "higher"),
    ("valid_edge_count", "higher"),
    # Quality (valid-only)
    ("keyphrase_recall_top30_valid_only", "higher"),
    ("retrieval_support_mean_valid_only", "higher"),
    ("edge_relation_vocab_rate_valid_only", "higher"),
    ("edge_citation_valid_rate_valid_only", "higher"),
    ("edge_endpoint_mention_rate_valid_only", "higher"),
    ("gate_tree_valid_rate", "higher"),
    ("gate_tree_valid_rate_valid_only", "higher"),
    # Stage 2 (Mode B)
    ("chapter_precision_tol0", "higher"),
    ("chapter_recall_tol0", "higher"),
    ("chapter_f1_tol0", "higher"),
    ("chapter_precision_pm1_page", "higher"),
    ("chapter_recall_pm1_page", "higher"),
    ("chapter_f1_pm1_page", "higher"),
    ("boilerplate_detected", "lower"),
    ("detected_section_count", "higher"),
    # System
    ("tokens_per_sec", "higher"),
    ("e2e_latency_ms", "lower"),
    ("call_latency_p50_ms", "lower"),
    ("call_latency_p95_ms", "lower"),
    ("input_tokens", "lower"),
    ("output_tokens", "lower"),
    ("tokens_per_node", "lower"),
    ("context_utilization", "lower"),
    ("cost_usd", "lower"),
]

# Key columns shown in the headline markdown tables (reliability & quality lead; tokens/sec as speed)
HEADLINE_COLS = [
    ("first_attempt_schema_valid_rate", "Schema Valid"),
    ("section_survival_rate", "Survival"),
    ("truncation_rate", "Truncated"),
    ("keyphrase_recall_top30", "KP Recall (paper)"),
    ("keyphrase_recall_top30_valid_only", "KP Recall (valid)"),
    ("section_coverage", "Sec Cov"),
    ("retrieval_support_mean", "Retr Supp"),
    ("edge_citation_valid_rate", "Edge Cite"),
    ("node_count", "Nodes"),
    ("tokens_per_sec", "Tok/s"),
    ("cost_usd", "USD"),
]


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    clean = [v for v in vals if v is not None]
    if not clean:
        return None, None
    mean = sum(clean) / len(clean)
    if len(clean) < 2:
        return round(mean, 4), 0.0
    var = sum((x - mean) ** 2 for x in clean) / (len(clean) - 1)
    return round(mean, 4), round(math.sqrt(var), 4)


def _fmt_ms(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "missing"
    return f"{mean:.3f} ± {std:.3f}" if std is not None else f"{mean:.3f}"


def generate_report(bench_dir: Path, models_file: Path = Path("models.yaml")) -> dict[str, Path]:
    """Build summary.csv, section_grid.csv, and report.md strictly from stored artifacts."""
    cfg = yaml.safe_load((bench_dir / "config.snapshot.yaml").read_text(encoding="utf-8"))
    frozen = json.loads((bench_dir / "sections.frozen.json").read_text(encoding="utf-8"))
    frozen_titles = [s["title"] for s in frozen.get("sections") or []]
    reps_expected = int(cfg.get("reps", 3))

    run_order_file = bench_dir / "run_order.json"
    run_order = json.loads(run_order_file.read_text(encoding="utf-8")) if run_order_file.exists() else []

    catalog_slugs: list[str] = []
    if models_file.exists():
        cat = yaml.safe_load(models_file.read_text(encoding="utf-8")) or {}
        catalog_slugs = list((cat.get("models") or {}).keys())

    # Discover all model dirs present + catalog slugs so never-run models appear as missing
    present_dirs = sorted(
        p.name for p in bench_dir.iterdir()
        if p.is_dir() and ((p / "model.json").exists() or (p / "mode_a").exists() or (p / "mode_b").exists())
    )
    all_slugs = list(dict.fromkeys(present_dirs + catalog_slugs))

    summary_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []

    for slug in all_slugs:
        mdir = bench_dir / slug
        model_info = json.loads((mdir / "model.json").read_text(encoding="utf-8")) if (mdir / "model.json").exists() else {}
        model_status = model_info.get("status", "not_run")

        for mode in ("mode_a", "mode_b"):
            mode_dir = mdir / mode
            rep_metrics: list[dict[str, float | None]] = []
            failed_reps = 0
            completed_reps = 0
            # Track section grid stats for Mode A
            sec_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"valid": 0, "total": 0, "nodes": [], "reasons": Counter()})

            if mode_dir.exists():
                for rep_idx in range(1, reps_expected + 1):
                    rdir = mode_dir / f"rep{rep_idx}"
                    mfile = rdir / "metrics.json"
                    if not mfile.exists():
                        continue
                    data = json.loads(mfile.read_text(encoding="utf-8"))
                    if data.get("failed"):
                        failed_reps += 1
                        continue
                    completed_reps += 1
                    mmap: dict[str, float | None] = {}
                    for m in data.get("metrics") or []:
                        # Prefer latest value per metric name (unique per doc/run)
                        mmap[m["name"]] = m.get("value")
                    rep_metrics.append(mmap)

                    # Populate model x section grid from calls.jsonl + maps/mindmap.json
                    if mode == "mode_a":
                        mm_file = rdir / "maps" / "mindmap.json"
                        mm = json.loads(mm_file.read_text(encoding="utf-8")) if mm_file.exists() else {}
                        nodes_by_sec = {s["title"]: len(s.get("nodes") or []) for s in (mm.get("sections") or [])}
                        cfile = rdir / "calls.jsonl"
                        if cfile.exists():
                            for line in cfile.read_text(encoding="utf-8").splitlines():
                                if not line.strip():
                                    continue
                                c = json.loads(line)
                                if c.get("stage") != "generation":
                                    continue
                                ch = c.get("chapter", "unknown")
                                sec_stats[ch]["total"] += 1
                                if c.get("output_valid"):
                                    sec_stats[ch]["valid"] += 1
                                    sec_stats[ch]["nodes"].append(nodes_by_sec.get(ch, 0))
                                else:
                                    reason = (
                                        "length" if c.get("finish_reason") == "length"
                                        else ("timeout" if c.get("finish_reason") == "timeout"
                                              else (c.get("parse_error") or c.get("error") or "unknown").split(":")[0])
                                    )
                                    sec_stats[ch]["reasons"][reason] += 1

            row: dict[str, Any] = {
                "model": slug,
                "mode": mode,
                "status": model_status if completed_reps == 0 else "ok",
                "reps_completed": completed_reps,
                "reps_failed": failed_reps,
            }
            for mname, _dir in SUMMARY_METRICS:
                vals = [rm[mname] for rm in rep_metrics if mname in rm and rm[mname] is not None]
                mean, std = _mean_std(vals)
                row[f"{mname}_mean"] = mean
                row[f"{mname}_std"] = std
            summary_rows.append(row)

            if mode == "mode_a" and completed_reps > 0:
                for title in frozen_titles:
                    st = sec_stats.get(title)
                    if not st:
                        continue
                    avg_n = round(sum(st["nodes"]) / len(st["nodes"]), 1) if st["nodes"] else 0.0
                    top_reasons = "; ".join(f"{k}({v})" for k, v in st["reasons"].most_common()) or "-"
                    grid_rows.append({
                        "model": slug,
                        "section": title,
                        "valid_reps": f"{st['valid']}/{st['total']}",
                        "mean_nodes_when_valid": avg_n,
                        "failure_reasons": top_reasons,
                    })

    # Write summary.csv
    summary_path = bench_dir / "summary.csv"
    fieldnames = ["model", "mode", "status", "reps_completed", "reps_failed"] + [
        f"{m}_{s}" for m, _ in SUMMARY_METRICS for s in ("mean", "std")
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})

    # Write section_grid.csv
    grid_path = bench_dir / "section_grid.csv"
    gfields = ["model", "section", "valid_reps", "mean_nodes_when_valid", "failure_reasons"]
    with grid_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=gfields)
        w.writeheader()
        w.writerows(grid_rows)

    # Write report.md (numbers strictly from summary_rows so they match summary.csv)
    lines = [
        f"# MAPSY Model Comparison Report — `{bench_dir.name}`",
        "",
        "## Methodological Caveats",
        "- **Single paper, no generalization**: All results are on a single paper (`attention.pdf`); do not generalize rankings to other domains or long books.",
        "- **Separate-session latency caveat**: Models run in independent invocations (`bench run --model <slug>`), so wall-clock latency comparisons across models are less reliable than reliability and quality comparisons. This report leads with **reliability and quality**, using **tokens/sec** as the primary speed figure.",
        "- **Run-to-run noise**: Differences smaller than the combined run-to-run standard deviation (`|Δ| < max(std_a, std_b)`) are labeled **noise**.",
        "- **Model-judged metrics**: Any model-judged metrics (none enabled in this deterministic baseline) are uncalibrated / relative only.",
        "- **Missing models**: Models that were never run or failed to load appear as `missing`, never as `0`.",
        "",
        f"**Run order**: {', '.join(run_order) if run_order else '(none recorded)'}",
        f"**Frozen sections ({len(frozen_titles)}, source=`{frozen.get('source')}`)**: {', '.join(frozen_titles)}",
        "",
    ]

    for mode, title in [("mode_a", "Mode A — Controlled (Frozen Sections)"), ("mode_b", "Mode B — End-to-End (Stage 2 Detect + Stage 3 Map)")]:
        lines.append(f"## {title}")
        lines.append("")
        mrows = [r for r in summary_rows if r["mode"] == mode]
        header = ["Model", "Reps (ok/fail)"] + [lbl for _, lbl in HEADLINE_COLS]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for r in mrows:
            cells = [r["model"], f"{r['reps_completed']}/{r['reps_failed']} ({r['status']})"]
            for mname, _lbl in HEADLINE_COLS:
                cells.append(_fmt_ms(r.get(f"{mname}_mean"), r.get(f"{mname}_std")))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

        # Pairwise noise check between completed models on key metrics
        ok_rows = [r for r in mrows if r["reps_completed"] > 0]
        if len(ok_rows) >= 2:
            lines.append("### Pairwise Noise Check (Mode " + mode[-1].upper() + ")")
            for i in range(len(ok_rows)):
                for j in range(i + 1, len(ok_rows)):
                    ra, rb = ok_rows[i], ok_rows[j]
                    notes = []
                    for mname in ("first_attempt_schema_valid_rate", "section_survival_rate", "keyphrase_recall_top30"):
                        ma, sa = ra.get(f"{mname}_mean"), ra.get(f"{mname}_std") or 0.0
                        mb, sb = rb.get(f"{mname}_mean"), rb.get(f"{mname}_std") or 0.0
                        if ma is not None and mb is not None:
                            diff = ma - mb
                            tag = "noise" if abs(diff) < max(sa, sb) else "signal"
                            notes.append(f"{mname}: Δ={diff:+.3f} ({tag})")
                    lines.append(f"- **{ra['model']} vs {rb['model']}**: " + "; ".join(notes))
            lines.append("")

    # Stage 2 table for Mode B
    lines.append("## Stage 2 Boundary Detection (Mode B Only)")
    lines.append("")
    s2_cols = [
        ("detected_section_count", "Sections"),
        ("boilerplate_detected", "Boilerplate"),
        ("chapter_f1_tol0", "F1 (tol 0)"),
        ("chapter_f1_pm1_page", "F1 (±1p)"),
        ("chapter_precision_pm1_page", "Prec (±1p)"),
        ("chapter_recall_pm1_page", "Rec (±1p)"),
    ]
    lines.append("| Model | " + " | ".join(lbl for _, lbl in s2_cols) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(s2_cols)) + " |")
    for r in [x for x in summary_rows if x["mode"] == "mode_b"]:
        cells = [r["model"]] + [_fmt_ms(r.get(f"{m}_mean"), r.get(f"{m}_std")) for m, _ in s2_cols]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # Model x Section Grid (Mode A)
    if grid_rows:
        lines.append("## Model × Section Grid (Mode A)")
        lines.append("")
        lines.append("| Model | Section | Valid Reps | Mean Nodes (when valid) | Failure Reasons |")
        lines.append("| --- | --- | --- | --- | --- |")
        for g in grid_rows:
            lines.append(f"| {g['model']} | {g['section']} | {g['valid_reps']} | {g['mean_nodes_when_valid']} | {g['failure_reasons']} |")
        lines.append("")

    report_path = bench_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"summary": summary_path, "section_grid": grid_path, "report": report_path}
