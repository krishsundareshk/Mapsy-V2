# MAPSY — Section/Chapter-wise Mind Map Generator & 3-Layer Evaluation Framework

## Repository Structure

```text
MAPSY/
├── mapsy/          # Core pipeline & web UI (opendataloader-pdf, BERTopic, Ollama/hosted providers, Cytoscape UI)
├── eval/           # 3-layer evaluation framework, SQLite DB (eval.db), & FastAPI dashboard
├── bench/          # One-model-per-invocation benchmark CLI (init / run / status / report)
├── data/           # Sample input PDFs (attention.pdf)
├── results/        # Saved experiment summaries (json_vs_markdown_summary.csv) & run artifacts (runs/)
├── models.yaml     # Model catalog (pinned Ollama tags & hosted pricing)
└── requirements.txt
```

## Setup

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

## Quick Commands

```bash
# 1. Start MAPSY Mind Map UI (http://localhost:8000)
.venv/bin/python -m uvicorn mapsy.app:app --port 8000

# 2. Start 3-Layer Evaluation Dashboard (http://localhost:8001)
.venv/bin/python -m uvicorn eval.dashboard:app --port 8001

# 3. Run Evaluation (JSON or Markdown mode)
.venv/bin/python -m eval.run_eval run data/attention.pdf --model qwen2.5:7b-instruct-q4_K_M --input-format markdown

# 4. Recompute deterministic metrics from saved artifacts (0 LLM calls)
.venv/bin/python -m eval.run_eval rerun results/runs/<run_folder>/attention

# 5. Run self-checks
.venv/bin/python -m eval.test_eval
```
