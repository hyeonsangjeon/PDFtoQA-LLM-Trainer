**English** | [한국어](README.ko.md)

# PDFtoQA-LLM-Trainer

**Air-gapped, local-first pipeline that turns private PDFs into deduplicated, source-grounded QA datasets for LoRA fine-tuning — without sending documents to external APIs.**

[![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F766E)](LICENSE)
[![Air-Gapped Local-First](https://img.shields.io/badge/mode-air--gapped%20local--first-1E293B)](#air-gapped-local-llm-presets--loopback-ssrf-guard)
[![CI](https://github.com/hyeonsangjeon/PDFtoQA-LLM-Trainer/actions/workflows/ci.yml/badge.svg)](https://github.com/hyeonsangjeon/PDFtoQA-LLM-Trainer/actions/workflows/ci.yml)

---

`PDFtoQA-LLM-Trainer` takes raw internal handbooks, manuals, or domain PDFs and produces clean, verified SFT datasets (Alpaca and ChatML `messages` JSONL) ready for **Unsloth QLoRA** (CUDA) or **`mlx-lm` LoRA** (Apple Silicon). Every local inference preset is locked to loopback addresses by a strict SSRF guard, and every generated QA pair passes bilingual (EN/KO) deduplication, numeric fidelity checks, refusal filtering, and source-grounding verification before reaching your training split.

![PDFtoQA offline terminal demo](assets/images/demo.gif)

## Architecture

![PDFtoQA-LLM-Trainer architecture](assets/images/architecture.svg)

<details>
<summary>Mermaid pipeline overview (expand)</summary>

```mermaid
flowchart LR
    PDF["Private PDFs<br/>(pypdf / optional unstructured)"] --> CHUNK["Deterministic Chunks<br/>SHA-256 + page metadata"]
    CHUNK --> GEN["QA Generation<br/>Loopback SSRF Guard<br/>ollama · mlx · vllm · mock<br/>(opt-in: bedrock · openai-compat)"]
    GEN --> FILTER["Bilingual Curation Filter<br/>Exact/Near Dedup · Numeric Fidelity<br/>Refusal Strip · Source Grounding"]
    FILTER --> FMT["Chunk-Grouped SFT Export<br/>Alpaca & ChatML messages JSONL"]
    FMT --> LORA["LoRA Fine-Tuning<br/>Unsloth (CUDA) · mlx-lm (Apple Silicon)"]
    LORA --> SERVE["Downstream Quantize & Serve<br/>hyeonsangjeon/tune-shrink-serve<br/>TorchAO INT4 + vLLM"]
```

</details>

---

## 1-Minute Offline Quickstart (Zero API Keys, Zero GPU)

Requires [`uv`](https://docs.astral.sh/uv/) and Python `>=3.11,<3.13` (pinned to `3.12` in `.python-version`).

```bash
# 1. Install core + dev + eval dependencies
make install

# 2. Run the full offline demo on the synthetic MIT handbook (4 pages, 4 chunks)
make demo

# 3. Reproduce the deterministic before/after curation benchmark + chart PNG
make eval

# 4. Run unit tests and the repository security & PII hygiene gate
make test
make audit-hygiene
```

All four commands run 100% locally on CPU with zero network traffic, using the synthetic MIT-licensed fixture `examples/sample_airgap_handbook.pdf` (generated deterministically by `scripts/generate_sample_pdf.py`).

### Honest Scope Boundary: Offline CI vs. Live GPU/MLX Training

| Scope | What `make demo` / `make eval` / CI **DOES** verify | What it **DOES NOT** execute |
| --- | --- | --- |
| **Execution environment** | CPU-only, zero API keys, zero network egress (`--preset mock`). | Live GPU/MLX LoRA weight updates, CUDA kernel compilation, or cloud API calls. |
| **Measured outputs** | Deterministic `pypdf` chunking, loopback SSRF validation, bilingual dedup/grounding/numeric/refusal filtering, chunk-grouped Alpaca & ChatML export, and `eval/results/offline_eval_summary.json`. | Post-training LoRA downstream accuracy, loss curves, or inference throughput/latency. |
| **Live GPU LoRA status** | Reported explicitly in `offline_eval_summary.json` as `live_gpu_lora_training: "not_executed_in_offline_ci"`. | Run `fine_tuning/03_train_unsloth_model.ipynb` (CUDA), `mlx_lm.lora` (Apple Silicon), or `pdftoqa eval --mode live` on your own hardware to measure live LoRA accuracy. |

---

## Air-Gapped Local LLM Presets & Loopback SSRF Guard

Inspect all built-in presets at any time with `uv run --python 3.12 pdftoqa presets`:

| Preset | Default Endpoint | Default Model | Network Scope |
| --- | --- | --- | --- |
| `ollama` | `http://127.0.0.1:11434/v1` | `qwen2.5:7b-instruct` | Local loopback only |
| `mlx` | `http://127.0.0.1:8080/v1` | `mlx-community/Qwen2.5-7B-Instruct-4bit` | Local loopback only |
| `vllm` | `http://127.0.0.1:8000/v1` | `Qwen/Qwen2.5-7B-Instruct` | Local loopback only |
| `mock` | *(offline, no HTTP)* | `deterministic-offline-mock-v1` | Zero network |
| `bedrock` *(optional)* | AWS Bedrock `converse` API | `anthropic.claude-3-5-sonnet-20241022-v2:0` | Opt-in (`--allow-remote` + `cloud-aws`) |
| `openai-compat` *(optional)* | Custom `--base-url` | `gpt-4o-mini` | Opt-in (`--allow-remote` + `--base-url`) |

### Local Workflow Examples (Ollama, Apple Silicon MLX, vLLM)

**1. Start a local loopback inference server (pick one):**

```bash
# Option A: Ollama (Linux / macOS / Windows)
ollama pull qwen2.5:7b-instruct
ollama serve

# Option B: Apple Silicon MLX (M1–M4 unified memory, fully offline)
mlx_lm.server --model mlx-community/Qwen2.5-7B-Instruct-4bit --host 127.0.0.1 --port 8080

# Option C: Local vLLM OpenAI-compatible server (CUDA GPU)
vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000
```

**2. Run extract → filter → chunk-grouped SFT export:**

```bash
# Step 1: Extract chunks and generate raw QA candidates locally (swap --preset to mlx or vllm)
uv run --python 3.12 pdftoqa extract \
  --pdf path/to/handbook.pdf \
  --chunks-out work/chunks.json \
  --output work/raw_qa.jsonl \
  --preset ollama \
  --model qwen2.5:7b-instruct \
  --domain "Internal Operations" \
  --num-questions 4

# Step 2: Deduplicate and verify source grounding + numeric fidelity
uv run --python 3.12 pdftoqa filter \
  --input work/raw_qa.jsonl \
  --chunks work/chunks.json \
  --output work/verified_qa.jsonl \
  --rejected-out work/rejected_qa.jsonl \
  --stats-out work/curation_stats.json \
  --dedup-threshold 0.78 \
  --min-grounding 0.45

# Step 3: Export train/eval splits grouped by chunk_id (no cross-split passage leakage)
uv run --python 3.12 pdftoqa format \
  --input work/verified_qa.jsonl \
  --output work/train_alpaca.jsonl \
  --eval-output work/eval_alpaca.jsonl \
  --format alpaca \
  --eval-ratio 0.2

# Export ChatML messages format for mlx-lm, TRL, or tune-shrink-serve
uv run --python 3.12 pdftoqa format \
  --input work/verified_qa.jsonl \
  --output work/train_messages.jsonl \
  --eval-output work/eval_messages.jsonl \
  --format messages \
  --eval-ratio 0.2
```

For scanned PDFs or complex multi-column tables, install the optional parser extra (`uv sync --extra unstructured`) and pass `--parser unstructured`.

### Strict Loopback SSRF Guard (`src/pdftoqa/presets.py`)

When handling regulated or proprietary PDFs, accidental outbound requests are a real risk. `validate_endpoint_url()` enforces four invariants before every request:

1. **Loopback-only local presets:** `ollama`, `mlx`, and `vllm` accept only `http`/`https` URLs pointing to `127.0.0.1`, `::1`, or `localhost` (with DNS resolution verified to return exclusively loopback IPs, blocking `/etc/hosts` or DNS-rebinding tricks).
2. **Unconditional metadata & link-local blocks:** Cloud metadata ranges and hostnames (`169.254.0.0/16`, `fe80::/10`, `0.0.0.0`, `::`, `metadata.google.internal`, IPv4-mapped IPv6 variants) are rejected **even when `--allow-remote` is passed**.
3. **No embedded credentials or non-HTTP schemes:** `user:pass@host`, `file://`, `gopher://`, and IPv6 zone IDs are always rejected.
4. **Explicit cloud opt-in:** Remote providers (`bedrock`, `openai-compat`) fail closed unless `--allow-remote` is passed explicitly.

---

## QA Deduplication & Source-Grounding Verification (`make eval`)

Raw synthetic QA pairs commonly suffer from overlapping-chunk duplicates, hallucinated numbers/thresholds, non-answer refusals (`"not mentioned"`, `"제시되어 있지 않습니다"`), and unsupported claims. `src/pdftoqa/filters.py` applies content-only bilingual (EN/KO) verification with Korean particle stripping, Hangul 2-gram shingles, character 3-gram + token Jaccard deduplication (`--dedup-threshold 0.78`), strict numeric token verification (integers, decimals, percentages, IPv4/CIDR, scientific notation), refusal detection, and a grounding threshold (`--min-grounding 0.45`).

![Offline Before/After Curation Chart](assets/images/eval_before_after.png)

### Verified Offline Curation Metrics (`eval/results/offline_eval_summary.json`)

Measured deterministically via `make eval` on `examples/sample_airgap_handbook.pdf` (`4` pages, `4` chunks; `36` raw candidate pairs → `16` verified, `20` rejected: `4` exact duplicates, `4` near-duplicates, `4` numeric hallucinations, `4` refusals, `4` ungrounded hallucinations):

| Metric | Raw Unfiltered (`36` pairs) | Curated Verified (`16` pairs) |
| --- | ---: | ---: |
| **Grounding Pass Rate** | `66.7%` | **`100.0%`** |
| **Numeric Fidelity** | `88.9%` | **`100.0%`** |
| **Unique (Non-Duplicate) Rate** | `72.2%` | **`100.0%`** |
| **Clean (Non-Refusal) Rate** | `88.9%` | **`100.0%`** |
| **Mean Grounding Score** | `0.79` (`0.793`) | **`1.00`** (`1.0`) |
| **Live GPU LoRA Training** | — | `not_executed_in_offline_ci` |

> **Important:** The table above measures **deterministic offline curation quality** (how cleanly the filter removes controlled failure modes from raw synthetic QA pairs). It is **not** a live LoRA model accuracy benchmark.

### Live Local Model Evaluation (`--mode live`)

Once you train a LoRA adapter on your own CUDA GPU or Apple Silicon Mac, evaluate both the base model and your fine-tuned model on the held-out chunk-grouped eval split (`token_f1` + `numeric_exact_match_accuracy`):

```bash
uv run --python 3.12 pdftoqa eval \
  --mode live \
  --eval-file work/eval_alpaca.jsonl \
  --preset ollama \
  --model my-domain-lora \
  --output-dir work/live_eval
```

---

## LoRA Fine-Tuning & Downstream Handoff (`tune-shrink-serve`)

### Fine-Tuning Notebooks (`fine_tuning/`)

- [`fine_tuning/01_setup_environment.ipynb`](fine_tuning/01_setup_environment.ipynb) — Hardware check and setup for **NVIDIA CUDA (Unsloth QLoRA)** or **Apple Silicon (`mlx-lm` LoRA)**.
- [`fine_tuning/02_prepare_training_data.ipynb`](fine_tuning/02_prepare_training_data.ipynb) — Converts verified QA JSONL (`examples/qa_pairs_verified.jsonl`) into both **Alpaca** (`examples/train_data.jsonl`) and **ChatML `messages`** (`examples/train_messages.jsonl`).
- [`fine_tuning/03_train_unsloth_model.ipynb`](fine_tuning/03_train_unsloth_model.ipynb) — Runs 4-bit QLoRA (`r=16`, `lora_alpha=32`) with Unsloth `FastLanguageModel` and TRL `SFTTrainer` on your CUDA GPU.

For Apple Silicon Macs without CUDA, train directly on the ChatML export using `mlx-lm`:

```bash
pip install mlx-lm
python -m mlx_lm.lora \
  --model mlx-community/Qwen2.5-3B-Instruct-4bit \
  --train \
  --data work \
  --iters 100 \
  --adapter-path adapters/domain-lora
```

### Downstream Quantization & Serving: `hyeonsangjeon/tune-shrink-serve`

`PDFtoQA-LLM-Trainer` is the **upstream data curation stage** of an end-to-end private LLM lifecycle:

1. **Upstream (`PDFtoQA-LLM-Trainer` — this repo):** Air-gapped PDF ingestion → deduplicated, source-grounded QA JSONL (`alpaca` / ChatML `messages`) → chunk-grouped train/eval split → LoRA fine-tuning.
2. **Downstream ([`hyeonsangjeon/tune-shrink-serve`](https://github.com/hyeonsangjeon/tune-shrink-serve)):** Takes your curated ChatML dataset or LoRA checkpoint through **Unsloth LoRA → TorchAO INT4 (PTQ/QAT) quantization → vLLM serving & throughput/cost benchmarking** (PyTorch Day Korea 2026).

Generate the ChatML dataset with `pdftoqa format --format messages --eval-output work/eval_messages.jsonl` and hand either `train_messages.jsonl` or your merged LoRA adapter straight into `tune-shrink-serve`.

---

## Optional Cloud Adapters & Docker

Local execution via `uv` and loopback presets is the default path. Cloud adapters and Docker are strictly optional.

### Optional AWS Bedrock Adapter

Install the lazy-imported `boto3` extra and opt in explicitly with `--allow-remote` (use IAM roles or the standard AWS credential chain — never commit static keys):

```bash
uv sync --python 3.12 --extra cloud-aws
uv run --python 3.12 pdftoqa extract \
  --pdf path/to/approved_doc.pdf \
  --output work/raw_qa.jsonl \
  --chunks-out work/chunks.json \
  --preset bedrock \
  --aws-region us-east-1 \
  --allow-remote
```

### Non-Root Docker Container & Optional SageMaker Batch

Build the modernized CPU-first, non-root `python:3.12-slim` image from the repository root:

```bash
# Default lightweight local CLI image
docker build -f pdf_qa_extraction/Dockerfile -t pdftoqa-local .

# Run air-gapped offline demo with zero network access
docker run --rm --network none -v "$(pwd)/work:/app/work" pdftoqa-local \
  demo --pdf /app/examples/sample_airgap_handbook.pdf --output-dir /app/work
```

For optional OCR (`--build-arg EXTRA=unstructured`), AWS Bedrock/SageMaker (`--build-arg EXTRA=cloud-aws`), backward-compatible `processing_local.py` / `processing.py` scripts, and the SageMaker Processing batch notebook (`pdf_qa_extraction/sagemaker_processingjob_pdf_qa_extraction.ipynb`), see [`pdf_qa_extraction/README.md`](pdf_qa_extraction/README.md).

---

## Portable Agent Skill (`SKILL.md`)

[`SKILL.md`](SKILL.md) packages the air-gapped curation workflow as a portable skill (`pdftoqa-airgap-dataset`) for coding agents. It encodes the core safety invariants — zero unintended cloud egress, strict separation between offline curation metrics and live GPU LoRA scores, PII scrubbing before fine-tuning, and chunk-grouped splitting — alongside copy-paste commands from PDF ingest through downstream handoff to `tune-shrink-serve`.

---

## Repository Layout

```text
.
├── src/pdftoqa/                  # Core Python package (cli, presets, pdf_ingest, llm_client, filters, formatter, eval_pipeline)
├── tests/                        # Pytest suite (SSRF guard, dedup/grounding filters, pipeline/eval, hygiene audit)
├── examples/                     # Synthetic MIT sample PDF (4 pages) & generated demo JSON/JSONL artifacts
├── eval/results/                 # Reproducible offline_eval_summary.json & verified_qa_pairs.jsonl
├── fine_tuning/                  # 01_setup_environment, 02_prepare_training_data, 03_train_unsloth_model notebooks
├── pdf_qa_extraction/            # Non-root Dockerfile, processing_local.py, processing.py, optional SageMaker notebook
├── scripts/                      # generate_sample_pdf.py & audit_repo_hygiene.py
├── assets/images/                # architecture.svg, demo.gif, eval_before_after.png
├── .github/workflows/ci.yml      # Ruff lint, pytest, hygiene gate, and reproducible offline eval CI
├── Makefile                      # install, sample-pdf, demo, eval, test, lint, audit-hygiene, clean
├── SKILL.md                      # Portable agent playbook
├── SECURITY.md                   # Threat model, loopback SSRF guardrails, vulnerability disclosure
├── CONTRIBUTING.md               # Development setup and PR verification checklist
└── LICENSE                       # MIT License
```

---

## Security, Privacy & License

- **Security & SSRF Model:** Review [`SECURITY.md`](SECURITY.md) for loopback enforcement details and private vulnerability reporting.
- **PII Hygiene:** LoRA adapters memorize rare names, credentials, and identifiers. Scrub sensitive fields from source PDFs before fine-tuning and run `make audit-hygiene` before committing fixtures.
- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local checks and PR requirements.
- **License:** Released under the [MIT License](LICENSE).
