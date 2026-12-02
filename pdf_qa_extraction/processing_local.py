"""Local-first backward-compatible PDF-to-QA extraction and curation entrypoint.

Delegates all PDF chunking, SSRF-guarded LLM inference, deduplication, and
source-grounding verification to the ``pdftoqa`` package.

Defaults to the air-gapped local ``ollama`` preset (``http://127.0.0.1:11434/v1``)
with zero hardcoded cloud credentials or third-party sample paths. Pass
``--preset mock`` for 100% offline deterministic execution without any LLM server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Allow direct script execution before editable package installation.
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pdftoqa.filters import curate_qa_pairs  # noqa: E402
from pdftoqa.formatter import format_qa_record, write_jsonl  # noqa: E402
from pdftoqa.llm_client import generate_qa_for_chunk  # noqa: E402
from pdftoqa.pdf_ingest import extract_chunks_from_pdf, save_chunks  # noqa: E402
from pdftoqa.presets import (  # noqa: E402
    PRESETS,
    SSRFValidationError,
    resolve_provider_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for local PDF-to-QA extraction and curation."""
    parser = argparse.ArgumentParser(
        prog="processing_local.py",
        description=(
            "Air-gapped local PDF -> curated QA JSONL entrypoint backed by pdftoqa."
        ),
    )
    parser.add_argument(
        "--pdf",
        default=os.environ.get("PDF_PATH", "examples/sample_airgap_handbook.pdf"),
        help="Input PDF path (default: $PDF_PATH or examples/sample_airgap_handbook.pdf).",
    )
    parser.add_argument(
        "--output",
        default=os.environ.get("OUTPUT_PATH", "eval/local_output/qa_pairs_verified.jsonl"),
        help="Output verified QA JSONL path.",
    )
    parser.add_argument(
        "--chunks-out",
        default=os.environ.get("CHUNKS_OUT"),
        help="Optional path to persist extracted chunks JSON.",
    )
    parser.add_argument(
        "--rejected-out",
        default=os.environ.get("REJECTED_OUT"),
        help="Optional path to persist rejected QA records with reasons.",
    )
    parser.add_argument(
        "--format",
        choices=("raw", "alpaca", "messages"),
        default=os.environ.get("OUTPUT_FORMAT", "raw"),
        help="Output record schema (default: raw verified QA with grounding scores).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default=os.environ.get("PDFTOQA_PRESET", "ollama"),
        help="LLM preset (default: $PDFTOQA_PRESET or ollama).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("PDFTOQA_BASE_URL"),
        help="Optional OpenAI-compatible endpoint URL override (loopback guarded).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("PDFTOQA_MODEL"),
        help="Optional model override.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("PDFTOQA_API_KEY"),
        help="Optional API key for remote endpoints.",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly allow non-loopback or cloud endpoints.",
    )
    parser.add_argument(
        "--aws-region",
        default=os.environ.get("AWS_REGION"),
        help="Optional AWS region when using --preset bedrock --allow-remote.",
    )
    parser.add_argument(
        "--parser",
        choices=("pypdf", "unstructured"),
        default=os.environ.get("PDFTOQA_PARSER", "pypdf"),
        help="PDF parser backend (default: pypdf).",
    )
    parser.add_argument(
        "--domain",
        default=os.environ.get("DOMAIN", "Technical Operations"),
        help="Domain description passed to the QA generation prompt.",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=int(os.environ.get("NUM_QUESTIONS", "4")),
        help="Target QA pairs generated per chunk (default: 4).",
    )
    parser.add_argument(
        "--language",
        choices=("auto", "en", "ko"),
        default=os.environ.get("PDFTOQA_LANGUAGE", "auto"),
        help="Output QA language (default: auto).",
    )
    parser.add_argument("--dedup-threshold", type=float, default=0.78)
    parser.add_argument("--min-grounding", type=float, default=0.45)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def run_local_processing(args: argparse.Namespace) -> dict[str, Any]:
    """Execute extract -> curate -> write JSONL and return curation statistics."""
    config = resolve_provider_config(
        preset=args.preset,
        base_url=args.base_url,
        model=args.model,
        allow_remote=args.allow_remote,
        api_key=args.api_key,
        aws_region=args.aws_region,
    )

    chunks = extract_chunks_from_pdf(args.pdf, parser=args.parser)
    if args.chunks_out:
        save_chunks(chunks, args.chunks_out)

    raw_pairs: list[dict[str, Any]] = []
    for chunk in chunks:
        raw_pairs.extend(
            generate_qa_for_chunk(
                chunk,
                config,
                domain=args.domain,
                num_questions=args.num_questions,
                language=args.language,
                timeout=args.timeout,
            )
        )

    chunks_by_id = {chunk.chunk_id: chunk.text for chunk in chunks}
    outcome = curate_qa_pairs(
        raw_pairs,
        chunks_by_id,
        dedup_threshold=args.dedup_threshold,
        min_grounding=args.min_grounding,
    )

    if args.format == "raw":
        records_to_write = outcome.verified
    else:
        records_to_write = [
            format_qa_record(item, fmt=args.format) for item in outcome.verified
        ]

    out_path = write_jsonl(records_to_write, args.output)
    if args.rejected_out:
        write_jsonl(outcome.rejected, args.rejected_out)

    stats = dict(outcome.stats)
    stats["output_path"] = str(out_path)
    stats["preset"] = config.preset
    stats["model"] = config.model
    stats["chunks_extracted"] = len(chunks)
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for local PDF-to-QA extraction."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        stats = run_local_processing(args)
    except (SSRFValidationError, FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(
        f"[processing_local] preset={stats['preset']} model={stats['model']} "
        f"chunks={stats['chunks_extracted']} raw={stats['total_input']} "
        f"verified={stats['verified_count']} rejected={stats['rejected_count']} "
        f"-> {stats['output_path']}"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
