"""One-model-per-invocation benchmark CLI: init, run, status, report."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from bench.env import (
    build_frozen_sections,
    current_lock_payload,
    env_snapshot,
    gpu_cpu_snapshot,
    ollama_installed_models,
    sha256_str,
    verify_lock,
)
from bench.report import generate_report
from eval.db import connect, create_run, insert_llm_calls, insert_metrics
from eval.run_eval import evaluate_from_artifacts, save_rep_artifacts
from mapsy.parser import extract_elements, parse_pdf
from mapsy.pipeline import run_pipeline
from mapsy.providers import get_provider

BENCHMARKS_ROOT = Path("benchmarks")


def cmd_init(args: argparse.Namespace) -> None:
    bench_dir = BENCHMARKS_ROOT / args.benchmark_id
    if (bench_dir / "benchmark.lock.json").exists() and not args.force:
        raise SystemExit(f"Benchmark '{args.benchmark_id}' already initialized at {bench_dir}. Use --force to overwrite.")
    bench_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = args.pdf.resolve()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    print(f"Parsing {pdf_path.name} once via opendataloader-pdf...", flush=True)
    parsed_json, parse_ms = parse_pdf(pdf_path)
    (bench_dir / "parse_cache.json").write_text(json.dumps(parsed_json, ensure_ascii=False), encoding="utf-8")

    elements = extract_elements(parsed_json)
    frozen = build_frozen_sections(pdf_path, elements)
    frozen["parse_ms"] = round(parse_ms, 2)
    (bench_dir / "sections.frozen.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")

    cfg = current_lock_payload(pdf_path, reps=args.reps)
    (bench_dir / "config.snapshot.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")

    lock_blob = {"config": cfg, "frozen_sections_sha256": sha256_str(json.dumps(frozen["sections"], sort_keys=True))}
    lock_blob["lock_sha256"] = sha256_str(json.dumps(lock_blob, sort_keys=True))
    (bench_dir / "benchmark.lock.json").write_text(json.dumps(lock_blob, indent=2), encoding="utf-8")
    (bench_dir / "env.json").write_text(json.dumps(env_snapshot(), indent=2), encoding="utf-8")

    print(
        f"Initialized benchmark '{args.benchmark_id}' ({len(frozen['sections'])} frozen sections from {frozen['source']}, "
        f"parse {parse_ms:.0f}ms, lock {lock_blob['lock_sha256'][:12]})"
    )


def cmd_run(args: argparse.Namespace) -> None:
    bench_dir = BENCHMARKS_ROOT / args.benchmark_id
    _lock, cfg = verify_lock(bench_dir)

    catalog = yaml.safe_load(args.models_file.read_text(encoding="utf-8")) or {}
    models = catalog.get("models") or {}
    if args.model not in models:
        raise SystemExit(f"Model slug '{args.model}' not found in {args.models_file}. Available: {', '.join(models)}")
    mspec = models[args.model]
    provider_name = str(mspec["provider"]).lower()
    model_id = str(mspec["model_id"])

    if provider_name == "ollama" and model_id.endswith(":latest"):
        raise SystemExit(f"Refusing unpinned ':latest' tag for {args.model}: {model_id}")

    mdir = bench_dir / args.model
    mdir.mkdir(parents=True, exist_ok=True)

    was_preinstalled = True
    ollama_meta: dict[str, Any] = {}
    if provider_name == "ollama":
        installed = ollama_installed_models()
        was_preinstalled = model_id in installed
        if not was_preinstalled:
            need_gb = float(mspec.get("size_gb") or 5.0)
            free_gb = shutil.disk_usage(Path.home()).free / (1024**3)
            if free_gb < need_gb * 1.2:
                raise SystemExit(f"Insufficient disk space to pull {model_id}: need ~{need_gb*1.2:.1f}GB, free {free_gb:.1f}GB")
            print(f"Pulling {model_id} via ollama...", flush=True)
            proc = subprocess.run(["ollama", "pull", model_id], capture_output=True, text=True)
            if proc.returncode != 0:
                model_rec = {
                    "slug": args.model, "provider": provider_name, "model_id": model_id,
                    "was_preinstalled": False, "status": "failed", "failure_reason": f"ollama pull failed: {proc.stderr.strip()}",
                }
                (mdir / "model.json").write_text(json.dumps(model_rec, indent=2), encoding="utf-8")
                print(f"Model pull failed (logged): {model_rec['failure_reason']}")
                return
            installed = ollama_installed_models()
        ollama_meta = installed.get(model_id, {})

    gpu_before = gpu_cpu_snapshot()
    provider = get_provider(provider_name, base_url=mspec.get("base_url"), api_key_env=mspec.get("api_key_env"))

    print(f"Warming up {args.model} ({model_id})...", flush=True)
    warm = provider.generate(
        [{"role": "user", "content": "Return empty JSON object {}."}],
        {"model": model_id, "format": "json", "temperature": 0.0, "num_ctx": int(cfg["num_ctx"]), "num_predict": 16, "timeout_s": 120.0},
    )
    if warm.error:
        model_rec = {
            "slug": args.model, "provider": provider_name, "model_id": model_id,
            "tag": model_id, "digest": ollama_meta.get("digest"), "size_bytes": ollama_meta.get("size"),
            "quantization": mspec.get("quantization") or (ollama_meta.get("details") or {}).get("quantization_level"),
            "was_preinstalled": was_preinstalled, "status": "failed",
            "failure_reason": f"warmup failed: {warm.error}", "env": env_snapshot(),
            "gpu_before": gpu_before, "gpu_after": gpu_cpu_snapshot(),
        }
        (mdir / "model.json").write_text(json.dumps(model_rec, indent=2), encoding="utf-8")
        print(f"Model warm-up failed (logged, exiting cleanly): {warm.error}")
        return

    parsed_json = json.loads((bench_dir / "parse_cache.json").read_text(encoding="utf-8"))
    frozen_data = json.loads((bench_dir / "sections.frozen.json").read_text(encoding="utf-8"))
    frozen_sections = frozen_data["sections"]
    pdf_path = Path(cfg["pdf_path"])
    reps = int(cfg["reps"])
    parse_ms = float(frozen_data.get("parse_ms", 0.0))
    page_count = int(frozen_data.get("num_pages", 1))
    in_price = mspec.get("input_price_per_1m")
    out_price = mspec.get("output_price_per_1m")

    all_reps_ok = True
    for mode, use_frozen in [("mode_a", frozen_sections), ("mode_b", None)]:
        for rep in range(1, reps + 1):
            rdir = mdir / mode / f"rep{rep}"
            if (rdir / "metrics.json").exists():
                print(f"Skipping {args.model} {mode} rep{rep} (metrics.json exists)", flush=True)
                continue
            print(f"\n=== Running {args.model} | {mode} | rep {rep}/{reps} ===", flush=True)
            try:
                res = run_pipeline(
                    pdf_path,
                    model=model_id,
                    max_chars=int(cfg["max_chars"]),
                    parsed_json=parsed_json,
                    parse_ms=parse_ms,
                    provider=provider,
                    num_ctx=int(cfg["num_ctx"]),
                    frozen_sections=use_frozen,
                )
                save_rep_artifacts(
                    rdir, pdf_path, res, parse_ms=parse_ms, page_count=page_count,
                    reference_sections=frozen_sections, input_cost_per_1m=in_price,
                    output_cost_per_1m=out_price, max_chars=int(cfg["max_chars"]), write_parsed=False,
                )
                metrics, calls, _meta = evaluate_from_artifacts(rdir, parsed_json_override=parsed_json)
                with connect() as conn:
                    rid = create_run(
                        conn, system="Mapsy", config_hash=res["config_hash"],
                        model_versions={"generator": model_id, "provider": provider_name, "parser": "opendataloader-pdf-local"},
                        document_set=args.benchmark_id, notes=f"bench {args.benchmark_id} {args.model} {mode} rep{rep}",
                        benchmark_id=args.benchmark_id, model=args.model, mode=mode, rep=rep, artifact_dir=str(rdir.resolve()),
                    )
                    insert_llm_calls(conn, rid, calls)
                    insert_metrics(conn, rid, metrics)
            except Exception as exc:
                all_reps_ok = False
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "metrics.json").write_text(
                    json.dumps({"failed": True, "error": f"{type(exc).__name__}: {exc}", "metrics": []}, indent=2),
                    encoding="utf-8",
                )
                print(f"Rep failed (logged, continuing): {exc}", flush=True)

    model_rec = {
        "slug": args.model, "provider": provider_name, "model_id": model_id, "tag": model_id,
        "digest": ollama_meta.get("digest"), "size_bytes": ollama_meta.get("size"),
        "quantization": mspec.get("quantization") or (ollama_meta.get("details") or {}).get("quantization_level"),
        "input_price_per_1m": in_price, "output_price_per_1m": out_price,
        "was_preinstalled": was_preinstalled, "status": "ok" if all_reps_ok else "partial",
        "env": env_snapshot(), "gpu_before": gpu_before, "gpu_after": gpu_cpu_snapshot(),
    }
    (mdir / "model.json").write_text(json.dumps(model_rec, indent=2), encoding="utf-8")

    order_file = bench_dir / "run_order.json"
    order = json.loads(order_file.read_text(encoding="utf-8")) if order_file.exists() else []
    if args.model not in order:
        order.append(args.model)
        order_file.write_text(json.dumps(order, indent=2), encoding="utf-8")

    if args.cleanup and provider_name == "ollama" and not was_preinstalled:
        every_rep_written = all(
            (mdir / m / f"rep{r}" / "metrics.json").exists() for m in ("mode_a", "mode_b") for r in range(1, reps + 1)
        )
        if every_rep_written:
            print(f"Cleaning up non-preinstalled model: ollama rm {model_id}", flush=True)
            subprocess.run(["ollama", "rm", model_id], check=False)


def cmd_status(args: argparse.Namespace) -> None:
    bench_dir = BENCHMARKS_ROOT / args.benchmark_id
    if not bench_dir.exists():
        raise SystemExit(f"Benchmark '{args.benchmark_id}' not found at {bench_dir}")
    cfg = yaml.safe_load((bench_dir / "config.snapshot.yaml").read_text(encoding="utf-8"))
    reps = int(cfg.get("reps", 3))
    catalog = yaml.safe_load(args.models_file.read_text(encoding="utf-8")) or {}
    slugs = list((catalog.get("models") or {}).keys())
    for p in sorted(bench_dir.iterdir()):
        if p.is_dir() and p.name not in slugs and (p / "model.json").exists():
            slugs.append(p.name)

    total_bytes = sum(f.stat().st_size for f in bench_dir.rglob("*") if f.is_file())
    print(f"Benchmark: {args.benchmark_id} | Disk usage: {total_bytes / (1024*1024):.2f} MB | Expected reps/mode: {reps}")
    print(f"{'Model':20s} | {'Status':10s} | {'Mode A':8s} | {'Mode B':8s}")
    print("-" * 55)
    for slug in slugs:
        mdir = bench_dir / slug
        info = json.loads((mdir / "model.json").read_text(encoding="utf-8")) if (mdir / "model.json").exists() else {}
        status = info.get("status", "not_run")
        a_done = sum(1 for r in range(1, reps + 1) if (mdir / "mode_a" / f"rep{r}" / "metrics.json").exists())
        b_done = sum(1 for r in range(1, reps + 1) if (mdir / "mode_b" / f"rep{r}" / "metrics.json").exists())
        print(f"{slug:20s} | {status:10s} | {a_done}/{reps:d}      | {b_done}/{reps:d}")


def cmd_report(args: argparse.Namespace) -> None:
    bench_dir = BENCHMARKS_ROOT / args.benchmark_id
    if not bench_dir.exists():
        raise SystemExit(f"Benchmark '{args.benchmark_id}' not found at {bench_dir}")
    paths = generate_report(bench_dir, models_file=args.models_file)
    for k, p in paths.items():
        print(f"Wrote {k}: {p}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="bench", description="MAPSY one-model-per-invocation benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize benchmark lock, cached parse, and frozen sections")
    p_init.add_argument("--benchmark-id", required=True)
    p_init.add_argument("--pdf", type=Path, default=Path("data/attention.pdf"))
    p_init.add_argument("--reps", type=int, default=3)
    p_init.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run", help="Run Mode A + Mode B (3 reps each) for ONE model")
    p_run.add_argument("--benchmark-id", required=True)
    p_run.add_argument("--model", required=True, help="Model slug from models.yaml")
    p_run.add_argument("--models-file", type=Path, default=Path("models.yaml"))
    p_run.add_argument("--cleanup", action="store_true", help="Remove model via ollama rm after run if not preinstalled")

    p_status = sub.add_parser("status", help="Show completed reps, failed models, and disk usage")
    p_status.add_argument("--benchmark-id", required=True)
    p_status.add_argument("--models-file", type=Path, default=Path("models.yaml"))

    p_rep = sub.add_parser("report", help="Generate summary.csv, section_grid.csv, and report.md from stored artifacts only")
    p_rep.add_argument("--benchmark-id", required=True)
    p_rep.add_argument("--models-file", type=Path, default=Path("models.yaml"))

    args = parser.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()
