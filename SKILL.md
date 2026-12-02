---
name: pdftoqa-airgap-dataset
description: Convert local PDFs into deduplicated, source-grounded QA datasets for Unsloth or Apple Silicon MLX LoRA fine-tuning without sending sensitive documents to external APIs. Use when preparing domain QA datasets from internal manuals, policies, or technical handbooks, verifying grounding and numeric fidelity, exporting Alpaca/ChatML JSONL, or handing off curated datasets to tune-shrink-serve.
---

# Air-Gapped PDF → Grounded QA → LoRA Dataset Playbook

Use this skill whenever you need to turn private or domain-specific PDFs into clean, verified question-answer fine-tuning datasets locally using `pdftoqa` (`PDFtoQA-LLM-Trainer`).

## Core Safety & Quality Invariants

1. **Zero unintended cloud egress:** Default to local loopback presets (`ollama`, `mlx`, `vllm`) or offline `--preset mock`. Never pass `--allow-remote` unless the user explicitly approves a remote endpoint and the input PDFs are cleared for external transmission.
2. **Never fabricate training metrics:** Keep deterministic offline curation metrics (`make eval`) strictly separated from live GPU/MLX LoRA evaluation metrics.
3. **Scrub PII before fine-tuning:** LoRA adapters memorize rare names, addresses, and credentials. Audit source PDFs and generated JSONL with `make audit-hygiene` before training or committing sample fixtures.
4. **Prevent chunk leakage:** Always split train and eval sets grouped by `chunk_id` (`pdftoqa format --eval-ratio 0.2`) so overlapping passages never leak across splits.

## Workflow

### Step 1 — Inspect Local Runtime & Presets
```bash
uv run --python 3.12 pdftoqa presets
```
Choose the matching local loopback endpoint:
- **Ollama**: `--preset ollama` (`http://127.0.0.1:11434/v1`, e.g. `qwen2.5:7b-instruct`)
- **Apple Silicon MLX**: `--preset mlx` (`http://127.0.0.1:8080/v1`, run `mlx_lm.server --host 127.0.0.1 --port 8080`)
- **Local vLLM**: `--preset vllm` (`http://127.0.0.1:8000/v1`)
- **Zero-GPU / CI Smoke Test**: `--preset mock` (zero network, deterministic)

### Step 2 — Extract Chunks & Generate Raw QA Candidates
```bash
uv run --python 3.12 pdftoqa extract \
  --pdf path/to/handbook.pdf \
  --chunks-out work/chunks.json \
  --output work/raw_qa.jsonl \
  --preset ollama \
  --model qwen2.5:7b-instruct \
  --domain "Internal Operations" \
  --num-questions 4
```
For scanned PDFs or complex multi-column tables, install the optional parser extra (`uv sync --extra unstructured`) and pass `--parser unstructured`.

### Step 3 — Deduplicate & Verify Source Grounding
```bash
uv run --python 3.12 pdftoqa filter \
  --input work/raw_qa.jsonl \
  --chunks work/chunks.json \
  --output work/verified_qa.jsonl \
  --rejected-out work/rejected_qa.jsonl \
  --stats-out work/curation_stats.json \
  --dedup-threshold 0.78 \
  --min-grounding 0.45
```
Review `work/curation_stats.json` and spot-check `work/rejected_qa.jsonl`:
- `ungrounded_number:*` flags hallucinated metrics, dates, or thresholds absent from the source chunk.
- `refusal_or_non_answer` strips degenerate `"not mentioned"` / `"제시되어 있지 않습니다"` rows.
- `exact_duplicate` / `near_duplicate` keeps the highest-grounded QA candidate across overlapping chunks.

### Step 4 — Export SFT JSONL (Grouped Train/Eval Split)
- **For Unsloth LoRA (`fine_tuning/03_train_unsloth_model.ipynb`):**
  ```bash
  uv run --python 3.12 pdftoqa format \
    --input work/verified_qa.jsonl \
    --output work/train_alpaca.jsonl \
    --eval-output work/eval_alpaca.jsonl \
    --format alpaca \
    --eval-ratio 0.2
  ```
- **For `mlx-lm`, `trl`, or downstream quantization & serving (`hyeonsangjeon/tune-shrink-serve`):**
  ```bash
  uv run --python 3.12 pdftoqa format \
    --input work/verified_qa.jsonl \
    --output work/train_messages.jsonl \
    --eval-output work/eval_messages.jsonl \
    --format messages \
    --eval-ratio 0.2
  ```

### Step 5 — Evaluate Before/After Curation (and Optional Live Local Endpoint)
- Deterministic offline curation benchmark (zero GPU / zero API keys):
  ```bash
  make eval
  ```
- Optional live evaluation against a local base vs. LoRA-tuned loopback server:
  ```bash
  uv run --python 3.12 pdftoqa eval \
    --mode live \
    --eval-file work/eval_alpaca.jsonl \
    --preset ollama \
    --model my-lora-model \
    --output-dir work/live_eval
  ```

### Step 6 — Downstream Quantization & Serving Handoff
Once LoRA fine-tuning converges on your curated dataset, hand the trained checkpoint or ChatML JSONL off to [`hyeonsangjeon/tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve) for TorchAO INT4 (PTQ/QAT) compression, vLLM prefix-caching throughput benchmarking, and cost-per-1k-queries measurement.
