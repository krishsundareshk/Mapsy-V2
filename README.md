# MAPSY — Topic-wise Mind Map Generator & 3-Layer Evaluation Dashboard

Baseline single-call PDF-to-mindmap pipeline (`opendataloader-pdf` → Ollama → Cytoscape.js) with edge explanations and a 3-layer evaluation framework + web dashboard.

## Setup

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

Make sure Ollama is running locally (default model: `llama3.2:3b`, fits 8GB VRAM):

```bash
ollama list
```

## 1. Run the MAPSY Baseline App

```bash
.venv/bin/uvicorn mapsy.app:app --reload --port 8000
```

Open `http://localhost:8000`, upload a PDF, switch topics in the left sidebar, and click any **edge** to inspect its relationship explanation and cited paragraphs.

## 2. Run Evaluation (CLI)

Evaluate a single PDF or a folder of PDFs (batches `opendataloader-pdf` in one JVM call) and write results to `eval/eval.db`:

```bash
.venv/bin/python -m eval.run_eval run path/to/papers/ --model llama3.2:3b --doc-set baseline --mark-best
```

Import a NotebookLM export (`.md`, `.opml`/`.xml`, or `.json`) for Layer 2 head-to-head comparison:

```bash
.venv/bin/python -m eval.run_eval import-nlm path/to/export.md path/to/paper.pdf --doc-set baseline
```

## 3. Open the Evaluation Dashboard

```bash
.venv/bin/uvicorn eval.dashboard:app --reload --port 8001
```

Open `http://localhost:8001` to inspect Run Overview (gate status + vs. previous best), Layer 1 (pipeline diagnostics & lowest-agreement pages), Layer 2 (Mapsy vs. NotebookLM with bootstrap 95% CIs, win/tie/loss, and node counts), and Layer 3 (tokens, cost, latency, reliability, scaling plot, and raw LLM call log).

## 4. Run Self-Checks

```bash
.venv/bin/python -m eval.test_eval
```
