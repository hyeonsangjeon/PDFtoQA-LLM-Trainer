# `pdf_qa_extraction` — Local CLI, Docker Container & Optional SageMaker Batch

> **Local-first default:** All PDF chunking, SSRF-guarded LLM inference, deduplication, and source-grounding verification now live in the core [`pdftoqa`](../src/pdftoqa) package. Use the `pdftoqa` CLI directly for everyday air-gapped workflows, or use the Docker image and backward-compatible scripts in this directory when running containerized or optional AWS SageMaker batch jobs.
>
> See root docs: [English README](../README.md) | [한국어 README](../README.ko.md)

## Files in This Directory

| File | Purpose |
| --- | --- |
| `Dockerfile` | CPU-first, non-root (`appuser`) `python:3.12-slim` image with `ENTRYPOINT ["pdftoqa"]`. Supports optional `--build-arg EXTRA=unstructured` or `EXTRA=cloud-aws`. |
| `processing_local.py` | Backward-compatible local extraction + curation wrapper backed by `pdftoqa`. Defaults to local loopback `ollama` (`http://127.0.0.1:11434/v1`) or `--preset mock` for zero-network runs. |
| `processing.py` | Optional AWS SageMaker Processing Job entrypoint backed by `pdftoqa`. Defaults to `mock` locally and switches to `bedrock` (via IAM execution role) when `SAGEMAKER_PROCESSING=1`. |
| `sagemaker_processingjob_pdf_qa_extraction.ipynb` | Optional notebook for launching batch PDF-to-QA extraction jobs on Amazon SageMaker Processing with S3 input/output and ECR container images. |

---

## 1. Local Execution (Recommended Default)

Install dependencies via `uv` from the repository root (`Python >=3.11,<3.13`):

```bash
make install
```

### Primary CLI (`pdftoqa`)

```bash
# Offline zero-network demo on the synthetic MIT handbook
uv run --python 3.12 pdftoqa demo \
  --pdf examples/sample_airgap_handbook.pdf \
  --output-dir work/demo

# Local loopback Ollama extraction + grounding filter
uv run --python 3.12 pdftoqa extract \
  --pdf path/to/handbook.pdf \
  --chunks-out work/chunks.json \
  --output work/raw_qa.jsonl \
  --preset ollama \
  --model qwen2.5:7b-instruct \
  --num-questions 4

uv run --python 3.12 pdftoqa filter \
  --input work/raw_qa.jsonl \
  --chunks work/chunks.json \
  --output work/verified_qa.jsonl \
  --rejected-out work/rejected_qa.jsonl \
  --stats-out work/curation_stats.json
```

### Backward-Compatible Wrapper (`processing_local.py`)

If you have existing scripts invoking `processing_local.py`, it runs extract + curate in one step without any `.env` cloud credentials:

```bash
# 100% offline smoke test (zero network, zero API keys)
uv run --python 3.12 python pdf_qa_extraction/processing_local.py \
  --pdf examples/sample_airgap_handbook.pdf \
  --preset mock \
  --format alpaca \
  --output work/train_data.jsonl

# Against local loopback Ollama (default preset)
uv run --python 3.12 python pdf_qa_extraction/processing_local.py \
  --pdf path/to/handbook.pdf \
  --preset ollama \
  --model qwen2.5:7b-instruct \
  --domain "Internal Operations" \
  --output work/qa_pairs_verified.jsonl
```

---

## 2. Containerized Execution (Non-Root `python:3.12-slim` Docker)

Build from the **repository root** so `pyproject.toml`, `src/`, and `examples/` are included in the build context:

```bash
# Core CPU-first local CLI image (pypdf + stdlib, non-root appuser)
docker build -f pdf_qa_extraction/Dockerfile -t pdftoqa-local .

# Optional: add unstructured PDF/OCR parser
docker build -f pdf_qa_extraction/Dockerfile --build-arg EXTRA=unstructured -t pdftoqa-ocr .

# Optional: add AWS Bedrock/SageMaker adapter (lazy boto3)
docker build -f pdf_qa_extraction/Dockerfile --build-arg EXTRA=cloud-aws -t pdftoqa-aws .
```

### Run Offline Demo Inside an Air-Gapped Container

```bash
docker run --rm --network none \
  -v "$(pwd)/work:/app/work" \
  pdftoqa-local \
  demo --pdf /app/examples/sample_airgap_handbook.pdf --output-dir /app/work
```

### Connect Container to a Host Local LLM Server

Because the loopback SSRF guard permits only `127.0.0.1`, `::1`, and `localhost` by default:

- **Linux (`--network host` — stays strictly loopback):**
  ```bash
  docker run --rm --network host \
    -v "$(pwd)/work:/app/work" \
    pdftoqa-local \
    extract --pdf /app/work/handbook.pdf --output /app/work/raw_qa.jsonl --preset ollama
  ```
- **macOS / Windows Docker Desktop (`host.docker.internal`):** pass `--allow-remote` explicitly when crossing the VM network bridge to reach a host-side Ollama/MLX server:
  ```bash
  docker run --rm \
    -v "$(pwd)/work:/app/work" \
    pdftoqa-local \
    extract \
      --pdf /app/work/handbook.pdf \
      --output /app/work/raw_qa.jsonl \
      --preset ollama \
      --base-url http://host.docker.internal:11434/v1 \
      --allow-remote
  ```

---

## 3. Optional AWS SageMaker Processing Batch Pipeline

Only use this path when your documents are approved for AWS processing and you need managed batch scaling across many PDFs. **Never store static AWS access keys in `.env` files** — authenticate with an IAM execution role (`sagemaker.get_execution_role()`).

### Push the AWS-Enabled Image to Amazon ECR

Replace `<aws-region>` and `<aws-account-id>` with your own values:

```bash
docker build -f pdf_qa_extraction/Dockerfile --build-arg EXTRA=cloud-aws -t pdftoqa-aws .

aws ecr get-login-password --region <aws-region> \
  | docker login --username AWS --password-stdin <aws-account-id>.dkr.ecr.<aws-region>.amazonaws.com

aws ecr create-repository --repository-name pdftoqa-aws --region <aws-region>
docker tag pdftoqa-aws:latest <aws-account-id>.dkr.ecr.<aws-region>.amazonaws.com/pdftoqa-aws:latest
docker push <aws-account-id>.dkr.ecr.<aws-region>.amazonaws.com/pdftoqa-aws:latest
```

### Launch via `ScriptProcessor` or the Notebook

Open [`sagemaker_processingjob_pdf_qa_extraction.ipynb`](sagemaker_processingjob_pdf_qa_extraction.ipynb) and configure `ECR_IMAGE_URI` (and optionally `PDF_LOCAL_PATH`, `S3_PREFIX`). Inside the SageMaker container, `processing.py` automatically:

- Discovers all `.pdf` files under `/opt/ml/processing/input` (no hardcoded third-party filenames).
- Defaults to `--preset bedrock` with IAM credentials when `SAGEMAKER_PROCESSING=1` is set (and defaults safely to `--preset mock` during local dry-runs).
- Runs bilingual deduplication and source-grounding verification before writing `/opt/ml/processing/output/qa_pairs.jsonl` and `/opt/ml/processing/output/curation_stats.json`.

### Local Dry-Run of `processing.py` (Zero AWS Credentials)

```bash
uv run --python 3.12 python pdf_qa_extraction/processing.py \
  --pdf examples/sample_airgap_handbook.pdf \
  --output-dir work/sagemaker_dry_run \
  --preset mock
```

---

## Requirements

- **Local CLI / wrappers:** Python `>=3.11,<3.13`, `uv`, core dependency `pypdf`
- **Optional OCR:** `uv sync --extra unstructured`
- **Optional AWS Bedrock / SageMaker:** `uv sync --extra cloud-aws` (`boto3`) and an IAM role with Bedrock + S3 permissions
- **Optional Container Runtime:** Docker (CPU-only image by default; no `--gpus all` required)
