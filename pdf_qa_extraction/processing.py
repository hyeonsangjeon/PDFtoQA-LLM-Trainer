"""SageMaker Processing Job entrypoint backed by the ``pdftoqa`` package.

Reads PDF inputs from ``/opt/ml/processing/input`` (or ``--input-dir`` / ``--pdf``),
generates and curates source-grounded QA pairs, and writes verified output to
``/opt/ml/processing/output/qa_pairs.jsonl`` (plus ``curation_stats.json``).

Provider selection via ``PDFTOQA_PRESET`` or ``--preset``:
- When ``SAGEMAKER_PROCESSING=1`` (or ``true``) is set, defaults to ``bedrock``
  (with IAM role credentials via lazy-imported ``boto3``).
- Otherwise defaults to ``mock`` for safe zero-network local dry-runs, or accepts
  explicit ``--preset bedrock --allow-remote`` / local presets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pdftoqa.filters import curate_qa_pairs  # noqa: E402
from pdftoqa.formatter import write_jsonl  # noqa: E402
from pdftoqa.llm_client import generate_qa_for_chunk  # noqa: E402
from pdftoqa.pdf_ingest import extract_chunks_from_pdf  # noqa: E402
from pdftoqa.presets import (  # noqa: E402
    PRESETS,
    SSRFValidationError,
    resolve_provider_config,
)

DEFAULT_INPUT_DIR = "/opt/ml/processing/input"
DEFAULT_OUTPUT_DIR = "/opt/ml/processing/output"


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _discover_pdf_files(input_dir: Path, explicit_pdf: str | None) -> list[Path]:
    """Locate PDF files to process without hardcoding any third-party filenames."""
    if explicit_pdf:
        pdf_path = Path(explicit_pdf)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Input PDF not found: {pdf_path}")
        return [pdf_path]

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Processing input directory does not exist: {input_dir}. "
            "Pass --pdf or --input-dir explicitly."
        )

    pdfs = sorted(p for p in input_dir.rglob("*.pdf") if p.is_file())
    if not pdfs:
        raise FileNotFoundError(f"No .pdf files found under {input_dir}")
    return pdfs


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for SageMaker Processing Job execution."""
    in_sagemaker = _is_truthy(os.environ.get("SAGEMAKER_PROCESSING"))
    default_preset = os.environ.get("PDFTOQA_PRESET") or ("bedrock" if in_sagemaker else "mock")

    parser = argparse.ArgumentParser(
        prog="processing.py",
        description="SageMaker Processing Job PDF -> curated QA JSONL entrypoint.",
    )
    parser.add_argument(
        "--input-dir",
        default=os.environ.get("INPUT_DIR", DEFAULT_INPUT_DIR),
        help="Input directory containing PDF files (default: /opt/ml/processing/input).",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
        help="Output directory for qa_pairs.jsonl (default: /opt/ml/processing/output).",
    )
    parser.add_argument(
        "--pdf",
        default=os.environ.get("PDF_PATH"),
        help="Optional explicit PDF file path overriding --input-dir discovery.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default=default_preset,
        help="Provider preset (default: bedrock when SAGEMAKER_PROCESSING=1, else mock).",
    )
    parser.add_argument("--base-url", default=os.environ.get("PDFTOQA_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("PDFTOQA_MODEL"))
    parser.add_argument("--api-key", default=os.environ.get("PDFTOQA_API_KEY"))
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        default=in_sagemaker,
        help="Explicitly allow cloud/remote endpoints (auto-enabled when SAGEMAKER_PROCESSING=1).",
    )
    parser.add_argument("--aws-region", default=os.environ.get("AWS_REGION"))
    parser.add_argument(
        "--parser",
        choices=("pypdf", "unstructured"),
        default=os.environ.get("PDFTOQA_PARSER", "pypdf"),
    )
    parser.add_argument(
        "--domain",
        default=os.environ.get("DOMAIN", "Technical Operations"),
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=int(os.environ.get("NUM_QUESTIONS", "4")),
    )
    parser.add_argument(
        "--language",
        choices=("auto", "en", "ko"),
        default=os.environ.get("PDFTOQA_LANGUAGE", "auto"),
    )
    parser.add_argument("--dedup-threshold", type=float, default=0.78)
    parser.add_argument("--min-grounding", type=float, default=0.45)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def run_processing_job(args: argparse.Namespace) -> dict[str, Any]:
    """Process discovered PDFs and emit verified qa_pairs.jsonl + curation_stats.json."""
    config = resolve_provider_config(
        preset=args.preset,
        base_url=args.base_url,
        model=args.model,
        allow_remote=args.allow_remote,
        api_key=args.api_key,
        aws_region=args.aws_region,
    )

    pdf_files = _discover_pdf_files(Path(args.input_dir), args.pdf)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_chunks_by_id: dict[str, str] = {}
    all_raw_pairs: list[dict[str, Any]] = []

    for pdf_idx, pdf_file in enumerate(pdf_files, start=1):
        chunks = extract_chunks_from_pdf(pdf_file, parser=args.parser)
        for chunk in chunks:
            scoped_id = (
                f"doc{pdf_idx:02d}-{chunk.chunk_id}" if len(pdf_files) > 1 else chunk.chunk_id
            )
            chunk.chunk_id = scoped_id
            all_chunks_by_id[scoped_id] = chunk.text
            all_raw_pairs.extend(
                generate_qa_for_chunk(
                    chunk,
                    config,
                    domain=args.domain,
                    num_questions=args.num_questions,
                    language=args.language,
                    timeout=args.timeout,
                )
            )

    outcome = curate_qa_pairs(
        all_raw_pairs,
        all_chunks_by_id,
        dedup_threshold=args.dedup_threshold,
        min_grounding=args.min_grounding,
    )

    output_file = write_jsonl(outcome.verified, output_dir / "qa_pairs.jsonl")
    stats = dict(outcome.stats)
    stats["input_files"] = [pdf.name for pdf in pdf_files]
    stats["preset"] = config.preset
    stats["model"] = config.model
    stats["output_file"] = str(output_file)

    (output_dir / "curation_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for SageMaker Processing Job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        stats = run_processing_job(args)
    except (SSRFValidationError, FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(
        f"[processing] preset={stats['preset']} model={stats['model']} "
        f"files={len(stats['input_files'])} raw={stats['total_input']} "
        f"verified={stats['verified_count']} rejected={stats['rejected_count']} "
        f"-> {stats['output_file']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

