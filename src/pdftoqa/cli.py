"""Command-line interface for the air-gapped local-first pdftoqa pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pdftoqa.eval_pipeline import run_live_eval, run_offline_eval
from pdftoqa.filters import curate_qa_pairs
from pdftoqa.formatter import format_qa_record, read_jsonl, split_train_eval, write_jsonl
from pdftoqa.llm_client import generate_qa_for_chunk
from pdftoqa.pdf_ingest import extract_chunks_from_pdf, load_chunks, save_chunks
from pdftoqa.presets import (
    PRESETS,
    SSRFValidationError,
    list_presets,
    resolve_provider_config,
)


def _cmd_presets(args: argparse.Namespace) -> int:
    presets = list_presets()
    if args.json:
        payload = [
            {
                "name": p.name,
                "kind": p.kind,
                "base_url": p.base_url,
                "default_model": p.default_model,
                "requires_api_key": p.requires_api_key,
                "allow_remote_default": p.allow_remote_default,
                "description": p.description,
            }
            for p in presets
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"{'PRESET':<15} {'KIND':<14} {'DEFAULT BASE URL':<28} "
        f"{'DEFAULT MODEL':<38} {'DESCRIPTION'}"
    )
    print("-" * 125)
    for preset in presets:
        url_str = preset.base_url or "(offline / SDK)"
        print(
            f"{preset.name:<15} {preset.kind:<14} {url_str:<28} "
            f"{preset.default_model:<38} {preset.description}"
        )
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    config = resolve_provider_config(
        preset=args.preset,
        base_url=args.base_url,
        model=args.model,
        allow_remote=args.allow_remote,
        api_key=args.api_key,
        aws_region=args.aws_region,
    )
    chunks = extract_chunks_from_pdf(
        args.pdf,
        parser=args.parser,
        max_chars=args.max_chars,
        overlap_chars=args.overlap_chars,
        min_chars=args.min_chars,
    )

    if args.chunks_out:
        save_chunks(chunks, args.chunks_out)

    qa_pairs: list[dict[str, Any]] = []
    for chunk in chunks:
        qa_pairs.extend(
            generate_qa_for_chunk(
                chunk,
                config,
                domain=args.domain,
                num_questions=args.num_questions,
                language=args.language,
                timeout=args.timeout,
                mock_inject_noise=args.mock_inject_noise,
            )
        )

    out_path = write_jsonl(qa_pairs, args.output)
    print(
        f"[pdftoqa extract] preset={config.preset} model={config.model} "
        f"chunks={len(chunks)} qa_pairs={len(qa_pairs)} -> {out_path}"
    )
    return 0


def _cmd_filter(args: argparse.Namespace) -> int:
    qa_pairs = read_jsonl(args.input)
    chunks_path = Path(args.chunks)
    if chunks_path.suffix.lower() == ".pdf":
        chunks = extract_chunks_from_pdf(chunks_path, parser="pypdf")
    else:
        chunks = load_chunks(chunks_path)
    chunks_by_id = {chunk.chunk_id: chunk.text for chunk in chunks}

    outcome = curate_qa_pairs(
        qa_pairs,
        chunks_by_id,
        dedup_threshold=args.dedup_threshold,
        min_grounding=args.min_grounding,
    )

    clean_verified = [
        {k: v for k, v in item.items() if k != "mock_label"}
        for item in outcome.verified
    ]
    out_path = write_jsonl(clean_verified, args.output)

    if args.rejected_out:
        write_jsonl(outcome.rejected, args.rejected_out)
    if args.stats_out:
        stats_path = Path(args.stats_out)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(outcome.stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    s = outcome.stats
    print(
        f"[pdftoqa filter] input={s['total_input']} verified={s['verified_count']} "
        f"rejected={s['rejected_count']} (dup={s['exact_duplicates_removed']}+"
        f"{s['near_duplicates_removed']}, num_halluc={s['numeric_hallucinations_removed']}, "
        f"refusal={s['refusals_removed']}, ungrounded={s['ungrounded_removed']}) -> {out_path}"
    )
    return 0


def _cmd_format(args: argparse.Namespace) -> int:
    items = read_jsonl(args.input)
    if args.eval_output:
        train_items, eval_items = split_train_eval(
            items,
            eval_ratio=args.eval_ratio,
            seed=args.seed,
            group_by_chunk=not args.no_group_by_chunk,
        )
        train_formatted = [
            format_qa_record(
                item,
                fmt=args.format,
                system_prompt=args.system_prompt,
                include_metadata=args.include_metadata,
            )
            for item in train_items
        ]
        eval_formatted = [
            format_qa_record(
                item,
                fmt=args.format,
                system_prompt=args.system_prompt,
                include_metadata=args.include_metadata,
            )
            for item in eval_items
        ]
        train_out = write_jsonl(train_formatted, args.output)
        eval_out = write_jsonl(eval_formatted, args.eval_output)
        print(
            f"[pdftoqa format] format={args.format} train={len(train_formatted)} ({train_out}) "
            f"eval={len(eval_formatted)} ({eval_out})"
        )
        return 0

    formatted = [
        format_qa_record(
            item,
            fmt=args.format,
            system_prompt=args.system_prompt,
            include_metadata=args.include_metadata,
        )
        for item in items
    ]
    out_path = write_jsonl(formatted, args.output)
    print(f"[pdftoqa format] format={args.format} records={len(formatted)} -> {out_path}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.mode == "offline":
        summary = run_offline_eval(
            pdf_path=args.pdf,
            output_dir=args.output_dir,
            chart_out=args.chart_out,
            dedup_threshold=args.dedup_threshold,
            min_grounding=args.min_grounding,
            num_questions=args.num_questions,
        )
        before = summary["metrics_before_raw"]
        after = summary["metrics_after_curated"]
        counts = summary["counts"]
        print("=== PDFtoQA Deterministic Offline Curation Eval ===")
        print(
            f"PDF: {summary['input_pdf']} ({summary['chunks_extracted']} chunks) | "
            f"Raw: {counts['total_input']} -> Verified: {counts['verified_count']} "
            f"(Rejected: {counts['rejected_count']})"
        )
        print(
            f"  Grounding Pass Rate : {before['grounding_pass_rate_pct']:5.1f}% -> "
            f"{after['grounding_pass_rate_pct']:5.1f}%"
        )
        print(
            f"  Numeric Fidelity    : {before['numeric_fidelity_pct']:5.1f}% -> "
            f"{after['numeric_fidelity_pct']:5.1f}%"
        )
        print(
            f"  Unique (Non-Dup)    : {before['unique_non_duplicate_rate_pct']:5.1f}% -> "
            f"{after['unique_non_duplicate_rate_pct']:5.1f}%"
        )
        print(
            f"  Clean (Non-Refusal) : {before['clean_non_refusal_rate_pct']:5.1f}% -> "
            f"{after['clean_non_refusal_rate_pct']:5.1f}%"
        )
        print(f"Summary JSON : {Path(args.output_dir) / 'offline_eval_summary.json'}")
        print(f"Chart PNG    : {args.chart_out}")
        print("Note         : Live GPU LoRA training not executed in offline CI.")
        return 0

    if not args.eval_file:
        raise ValueError("--eval-file is required when running with --mode live.")
    config = resolve_provider_config(
        preset=args.preset,
        base_url=args.base_url,
        model=args.model,
        allow_remote=args.allow_remote,
        api_key=args.api_key,
        aws_region=args.aws_region,
    )
    live_summary = run_live_eval(
        eval_file=args.eval_file,
        config=config,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        timeout=args.timeout,
    )
    print(
        f"[pdftoqa eval live] preset={config.preset} model={config.model} "
        f"samples={live_summary['evaluated_samples']} "
        f"mean_token_f1={live_summary['mean_token_f1']} "
        f"numeric_acc={live_summary['numeric_exact_match_accuracy']}"
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_out = Path(args.chunks_out) if args.chunks_out else (out_dir / "chunks.json")

    chunks = extract_chunks_from_pdf(args.pdf, parser="pypdf")
    save_chunks(chunks, chunks_out)
    chunks_by_id = {chunk.chunk_id: chunk.text for chunk in chunks}

    mock_cfg = resolve_provider_config("mock")
    raw_pairs: list[dict[str, Any]] = []
    for chunk in chunks:
        raw_pairs.extend(
            generate_qa_for_chunk(
                chunk,
                mock_cfg,
                domain="Air-Gapped Operations",
                num_questions=args.num_questions,
                mock_inject_noise=args.inject_noise,
            )
        )

    outcome = curate_qa_pairs(
        raw_pairs,
        chunks_by_id,
        dedup_threshold=args.dedup_threshold,
        min_grounding=args.min_grounding,
    )
    clean_verified = [
        {k: v for k, v in item.items() if k != "mock_label"}
        for item in outcome.verified
    ]

    verified_path = write_jsonl(clean_verified, out_dir / "qa_pairs_verified.jsonl")
    write_jsonl(outcome.rejected, out_dir / "qa_pairs_rejected.jsonl")

    alpaca_records = [format_qa_record(item, fmt="alpaca") for item in clean_verified]
    messages_records = [format_qa_record(item, fmt="messages") for item in clean_verified]
    alpaca_path = write_jsonl(alpaca_records, out_dir / "train_data.jsonl")
    messages_path = write_jsonl(messages_records, out_dir / "train_messages.jsonl")

    s = outcome.stats
    print("=== PDFtoQA Air-Gapped Offline Demo (Zero API Keys, Zero Network) ===")
    print(f"1. Ingest PDF   : {Path(args.pdf).name} -> {len(chunks)} chunks ({chunks_out})")
    print(f"2. Generate QA  : preset=mock -> {s['total_input']} raw candidate pairs")
    print(
        f"3. Curate QA    : {s['verified_count']} verified / {s['rejected_count']} rejected "
        f"(mean grounding {s['mean_grounding_raw']:.2f} -> {s['mean_grounding_verified']:.2f})"
    )
    print(
        f"   Removed      : exact_dup={s['exact_duplicates_removed']} "
        f"near_dup={s['near_duplicates_removed']} "
        f"num_halluc={s['numeric_hallucinations_removed']} "
        f"refusal={s['refusals_removed']} "
        f"ungrounded={s['ungrounded_removed']}"
    )
    print(f"4. Export SFT   : Alpaca   -> {alpaca_path} ({len(alpaca_records)} rows)")
    print(f"                  ChatML   -> {messages_path} ({len(messages_records)} rows)")
    print(f"                  Verified -> {verified_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level pdftoqa CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pdftoqa",
        description="Air-gapped, local-first PDF -> verified QA -> LoRA dataset pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # presets
    p_presets = sub.add_parser("presets", help="List available local, mock, and cloud presets.")
    p_presets.add_argument("--json", action="store_true", help="Emit preset table as JSON.")
    p_presets.set_defaults(func=_cmd_presets)

    # extract
    p_extract = sub.add_parser("extract", help="Ingest a PDF and generate raw QA pairs.")
    p_extract.add_argument("--pdf", "-i", required=True, help="Input PDF file path.")
    p_extract.add_argument("--output", "-o", required=True, help="Output QA JSONL path.")
    p_extract.add_argument("--chunks-out", help="Optional path to save extracted chunks JSON.")
    p_extract.add_argument(
        "--preset",
        default="mock",
        choices=sorted(PRESETS.keys()),
        help="LLM backend preset (default: mock).",
    )
    p_extract.add_argument("--base-url", help="Override OpenAI-compatible base URL.")
    p_extract.add_argument("--model", help="Override model identifier.")
    p_extract.add_argument("--api-key", help="Optional API key (or set PDFTOQA_API_KEY).")
    p_extract.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly allow non-loopback or cloud endpoints.",
    )
    p_extract.add_argument("--aws-region", help="AWS region when using preset 'bedrock'.")
    p_extract.add_argument(
        "--parser",
        default="pypdf",
        choices=("pypdf", "unstructured"),
        help="PDF parser backend (default: pypdf).",
    )
    p_extract.add_argument("--max-chars", type=int, default=1800)
    p_extract.add_argument("--overlap-chars", type=int, default=200)
    p_extract.add_argument("--min-chars", type=int, default=80)
    p_extract.add_argument("--domain", default="Technical Operations")
    p_extract.add_argument("--num-questions", type=int, default=4)
    p_extract.add_argument("--language", default="auto", choices=("auto", "en", "ko"))
    p_extract.add_argument("--timeout", type=float, default=120.0)
    p_extract.add_argument(
        "--mock-inject-noise",
        action="store_true",
        help="Inject controlled failure modes in mock mode to benchmark curation.",
    )
    p_extract.set_defaults(func=_cmd_extract)

    # filter
    p_filter = sub.add_parser(
        "filter",
        help="Deduplicate and source-ground verify raw QA pairs against PDF chunks.",
    )
    p_filter.add_argument("--input", "-i", required=True, help="Input raw QA JSONL path.")
    p_filter.add_argument(
        "--chunks",
        "-c",
        required=True,
        help="Extracted chunks JSON path (or source PDF file).",
    )
    p_filter.add_argument("--output", "-o", required=True, help="Output verified QA JSONL path.")
    p_filter.add_argument("--rejected-out", help="Optional JSONL path for rejected QA pairs.")
    p_filter.add_argument("--stats-out", help="Optional JSON path for curation metrics.")
    p_filter.add_argument("--dedup-threshold", type=float, default=0.78)
    p_filter.add_argument("--min-grounding", type=float, default=0.45)
    p_filter.set_defaults(func=_cmd_filter)

    # format
    p_format = sub.add_parser(
        "format",
        help="Format verified QA JSONL into Alpaca or ChatML messages SFT datasets.",
    )
    p_format.add_argument("--input", "-i", required=True, help="Input verified QA JSONL path.")
    p_format.add_argument("--output", "-o", required=True, help="Output formatted train JSONL.")
    p_format.add_argument(
        "--eval-output",
        help="Optional held-out eval JSONL path (triggers chunk-grouped split).",
    )
    p_format.add_argument(
        "--format",
        "-f",
        default="alpaca",
        choices=("alpaca", "messages", "chatml"),
        help="Output SFT schema (default: alpaca).",
    )
    p_format.add_argument("--system-prompt", help="Custom system prompt for ChatML messages.")
    p_format.add_argument("--eval-ratio", type=float, default=0.2)
    p_format.add_argument("--seed", type=int, default=42)
    p_format.add_argument(
        "--no-group-by-chunk",
        action="store_true",
        help="Disable chunk-grouped splitting (allow chunk overlap between splits).",
    )
    p_format.add_argument(
        "--include-metadata",
        action="store_true",
        help="Include chunk provenance metadata in formatted records.",
    )
    p_format.set_defaults(func=_cmd_format)

    # eval
    p_eval = sub.add_parser(
        "eval",
        help="Run deterministic offline curation benchmark or live endpoint evaluation.",
    )
    p_eval.add_argument(
        "--mode",
        default="offline",
        choices=("offline", "live"),
        help="Evaluation mode (default: offline).",
    )
    p_eval.add_argument(
        "--pdf",
        default="examples/sample_airgap_handbook.pdf",
        help="Input PDF for offline curation benchmark.",
    )
    p_eval.add_argument(
        "--output-dir",
        default="eval/results",
        help="Directory for JSON summaries and artifacts.",
    )
    p_eval.add_argument(
        "--chart-out",
        default="assets/images/eval_before_after.png",
        help="PNG chart output path for offline evaluation.",
    )
    p_eval.add_argument("--dedup-threshold", type=float, default=0.78)
    p_eval.add_argument("--min-grounding", type=float, default=0.45)
    p_eval.add_argument("--num-questions", type=int, default=4)
    p_eval.add_argument("--eval-file", help="Held-out eval JSONL path for --mode live.")
    p_eval.add_argument(
        "--preset",
        default="ollama",
        choices=sorted(PRESETS.keys()),
        help="Provider preset for --mode live (default: ollama).",
    )
    p_eval.add_argument("--base-url", help="Override OpenAI-compatible URL for --mode live.")
    p_eval.add_argument("--model", help="Override model name for --mode live.")
    p_eval.add_argument("--api-key", help="Optional API key for --mode live.")
    p_eval.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly permit remote endpoints in --mode live.",
    )
    p_eval.add_argument("--aws-region", help="AWS region for --mode live --preset bedrock.")
    p_eval.add_argument("--max-samples", type=int, default=50)
    p_eval.add_argument("--timeout", type=float, default=120.0)
    p_eval.set_defaults(func=_cmd_eval)

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run the full deterministic offline PDF -> verified QA -> SFT JSONL demo.",
    )
    p_demo.add_argument(
        "--pdf",
        default="examples/sample_airgap_handbook.pdf",
        help="Input PDF path (default: examples/sample_airgap_handbook.pdf).",
    )
    p_demo.add_argument(
        "--output-dir",
        default="eval/demo_output",
        help="Directory for verified QA and formatted SFT JSONL outputs.",
    )
    p_demo.add_argument("--chunks-out", help="Optional custom path for extracted chunks JSON.")
    p_demo.add_argument("--dedup-threshold", type=float, default=0.78)
    p_demo.add_argument("--min-grounding", type=float, default=0.45)
    p_demo.add_argument("--num-questions", type=int, default=4)
    p_demo.add_argument(
        "--no-inject-noise",
        dest="inject_noise",
        action="store_false",
        default=True,
        help="Disable synthetic noise injection during the offline demo.",
    )
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (SSRFValidationError, FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
