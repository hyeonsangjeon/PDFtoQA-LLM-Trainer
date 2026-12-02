"""Reproducible offline curation evaluation, chart rendering, and live endpoint eval."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from pdftoqa.filters import (
    curate_qa_pairs,
    extract_content_tokens,
    extract_numeric_tokens,
)
from pdftoqa.formatter import read_jsonl, write_jsonl
from pdftoqa.llm_client import chat_completion_text, generate_qa_for_chunk
from pdftoqa.pdf_ingest import extract_chunks_from_pdf
from pdftoqa.presets import (
    ResolvedProviderConfig,
    resolve_provider_config,
    validate_endpoint_url,
)

LIVE_GPU_LORA_NOTE = (
    "Offline CI measures deterministic PDF extraction, deduplication, and "
    "source-grounding curation quality without API keys or GPU. Run "
    "fine_tuning/03_train_unsloth_model.ipynb or --mode live on CUDA/MLX "
    "hardware to measure live LoRA accuracy."
)


def render_before_after_chart(
    summary: dict[str, Any],
    chart_out: Path | str,
) -> Path:
    """Render a crisp grouped bar chart comparing Raw vs Curated dataset quality metrics."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'matplotlib' is required to render evaluation charts. "
            "Install it with: uv sync --extra eval"
        ) from exc

    before = summary["metrics_before_raw"]
    after = summary["metrics_after_curated"]
    counts = summary["counts"]

    labels = [
        "Grounding\nPass Rate",
        "Numeric\nFidelity",
        "Unique\n(Non-Dup)",
        "Clean\n(Non-Refusal)",
    ]
    raw_vals = [
        float(before["grounding_pass_rate_pct"]),
        float(before["numeric_fidelity_pct"]),
        float(before["unique_non_duplicate_rate_pct"]),
        float(before["clean_non_refusal_rate_pct"]),
    ]
    curated_vals = [
        float(after["grounding_pass_rate_pct"]),
        float(after["numeric_fidelity_pct"]),
        float(after["unique_non_duplicate_rate_pct"]),
        float(after["clean_non_refusal_rate_pct"]),
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    x_positions = list(range(len(labels)))
    bar_width = 0.34
    raw_x = [x - bar_width / 2 for x in x_positions]
    curated_x = [x + bar_width / 2 for x in x_positions]

    raw_bars = ax.bar(
        raw_x,
        raw_vals,
        width=bar_width,
        label="Raw Unfiltered",
        color="#94A3B8",
        edgecolor="#64748B",
        linewidth=0.6,
        zorder=3,
    )
    curated_bars = ax.bar(
        curated_x,
        curated_vals,
        width=bar_width,
        label="Dedup + Grounding Filter",
        color="#0F766E",
        edgecolor="#115E59",
        linewidth=0.6,
        zorder=3,
    )

    for bar in raw_bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2.0,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#475569",
            fontweight="bold",
        )

    for bar in curated_bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2.0,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0F766E",
            fontweight="bold",
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, fontsize=8.5, color="#1E293B")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color="#475569")
    ax.set_ylabel("Quality Rate (%)", fontsize=8.5, color="#334155")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=8,
        ncol=2,
    )

    fig.suptitle(
        "PDFtoQA Offline Curation Benchmark: Raw vs. Verified Dataset",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.text(
        0.5,
        0.905,
        "Deterministic offline synthetic eval (zero API keys, zero GPU) — "
        "Live GPU LoRA training not executed in CI",
        ha="center",
        va="top",
        fontsize=7.6,
        color="#475569",
    )

    footer = (
        f"Input PDF: {summary['input_pdf']} ({summary['chunks_extracted']} chunks)  |  "
        f"Raw: {counts['total_input']} pairs -> Verified: {counts['verified_count']} pairs  |  "
        "Live GPU LoRA: Not executed in offline CI"
    )
    fig.text(
        0.5,
        0.02,
        footer,
        ha="center",
        va="bottom",
        fontsize=6.9,
        color="#334155",
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#F1F5F9",
            "edgecolor": "#CBD5E1",
            "linewidth": 0.6,
        },
    )

    fig.tight_layout(rect=(0.01, 0.08, 0.99, 0.85))

    out_path = Path(chart_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_offline_eval(
    pdf_path: Path | str,
    output_dir: Path | str,
    chart_out: Path | str,
    *,
    dedup_threshold: float = 0.78,
    min_grounding: float = 0.45,
    num_questions: int = 4,
    domain: str = "Air-Gapped Operations",
) -> dict[str, Any]:
    """Run deterministic offline PDF -> noisy mock QA -> curation filter evaluation."""
    pdf_file = Path(pdf_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = extract_chunks_from_pdf(pdf_file, parser="pypdf")
    chunks_by_id = {chunk.chunk_id: chunk.text for chunk in chunks}

    mock_cfg = resolve_provider_config("mock")
    raw_pairs: list[dict[str, Any]] = []
    for chunk in chunks:
        raw_pairs.extend(
            generate_qa_for_chunk(
                chunk,
                mock_cfg,
                domain=domain,
                num_questions=num_questions,
                mock_inject_noise=True,
            )
        )

    outcome = curate_qa_pairs(
        raw_pairs,
        chunks_by_id,
        dedup_threshold=dedup_threshold,
        min_grounding=min_grounding,
    )
    stats = outcome.stats

    # Transparent audit tally of injected mock categories (filters never read mock_label).
    mock_audit_raw = dict(
        sorted(Counter(str(item.get("mock_label", "unlabeled")) for item in raw_pairs).items())
    )
    mock_audit_verified = dict(
        sorted(
            Counter(str(item.get("mock_label", "unlabeled")) for item in outcome.verified).items()
        )
    )

    metrics_before = {
        "grounding_pass_rate_pct": round(stats["grounding_pass_rate_raw"] * 100.0, 1),
        "numeric_fidelity_pct": round(stats["numeric_fidelity_rate_raw"] * 100.0, 1),
        "unique_non_duplicate_rate_pct": round((1.0 - stats["duplicate_rate_raw"]) * 100.0, 1),
        "clean_non_refusal_rate_pct": round((1.0 - stats["refusal_rate_raw"]) * 100.0, 1),
    }
    metrics_after = {
        "grounding_pass_rate_pct": round(stats["grounding_pass_rate_verified"] * 100.0, 1),
        "numeric_fidelity_pct": round(stats["numeric_fidelity_rate_verified"] * 100.0, 1),
        "unique_non_duplicate_rate_pct": round(
            (1.0 - stats["duplicate_rate_verified"]) * 100.0, 1
        ),
        "clean_non_refusal_rate_pct": round((1.0 - stats["refusal_rate_verified"]) * 100.0, 1),
    }

    summary: dict[str, Any] = {
        "evaluation_mode": "deterministic_offline_curation_eval",
        "live_gpu_lora_training": "not_executed_in_offline_ci",
        "live_gpu_lora_note": LIVE_GPU_LORA_NOTE,
        "input_pdf": pdf_file.name,
        "chunks_extracted": len(chunks),
        "parameters": {
            "dedup_threshold": dedup_threshold,
            "min_grounding": min_grounding,
            "num_questions_per_chunk": num_questions,
        },
        "counts": {
            "total_input": stats["total_input"],
            "verified_count": stats["verified_count"],
            "rejected_count": stats["rejected_count"],
            "exact_duplicates_removed": stats["exact_duplicates_removed"],
            "near_duplicates_removed": stats["near_duplicates_removed"],
            "numeric_hallucinations_removed": stats["numeric_hallucinations_removed"],
            "refusals_removed": stats["refusals_removed"],
            "ungrounded_removed": stats["ungrounded_removed"],
            "trivial_removed": stats["trivial_removed"],
        },
        "mean_grounding_score": {
            "raw": stats["mean_grounding_raw"],
            "verified": stats["mean_grounding_verified"],
        },
        "metrics_before_raw": metrics_before,
        "metrics_after_curated": metrics_after,
        "mock_injection_audit": {
            "raw_distribution": mock_audit_raw,
            "verified_distribution": mock_audit_verified,
        },
    }

    summary_path = out_dir / "offline_eval_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Strip internal mock_label before saving verified JSONL artifact.
    clean_verified = [
        {k: v for k, v in item.items() if k != "mock_label"}
        for item in outcome.verified
    ]
    write_jsonl(clean_verified, out_dir / "verified_qa_pairs.jsonl")

    render_before_after_chart(summary, chart_out)
    return summary


def _extract_eval_question_answer(record: dict[str, Any]) -> tuple[str, str]:
    """Extract (question, reference_answer) from Alpaca, ChatML messages, or raw QA JSONL."""
    if "messages" in record and isinstance(record["messages"], list):
        q = ""
        a = ""
        for msg in record["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower()
            if role == "user":
                q = str(msg.get("content", "")).strip()
            elif role == "assistant":
                a = str(msg.get("content", "")).strip()
        return q, a

    lowered = {str(k).lower(): v for k, v in record.items()}
    q = str(lowered.get("instruction") or lowered.get("question") or "").strip()
    a = str(lowered.get("output") or lowered.get("answer") or "").strip()
    return q, a


def _token_f1(prediction: str, reference: str) -> float:
    """Compute bilingual content-token F1 between a model prediction and reference answer."""
    pred_toks = extract_content_tokens(prediction)
    ref_toks = extract_content_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = len(pred_toks & ref_toks)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(ref_toks)
    return round(2.0 * precision * recall / (precision + recall), 4)


def run_live_eval(
    eval_file: Path | str,
    config: ResolvedProviderConfig,
    output_dir: Path | str,
    *,
    max_samples: int = 50,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Evaluate a validated local or remote LLM endpoint on a held-out eval JSONL file."""
    if config.kind == "mock":
        raise ValueError(
            "Live evaluation requires a live provider preset (ollama, mlx, vllm, bedrock, "
            "or openai-compat), not 'mock'."
        )
    if config.base_url:
        validate_endpoint_url(config.base_url, allow_remote=config.allow_remote)

    eval_path = Path(eval_file)
    if not eval_path.is_file():
        raise FileNotFoundError(f"Eval JSONL file not found: {eval_path}")

    records = read_jsonl(eval_path)[: max(1, max_samples)]
    per_sample: list[dict[str, Any]] = []
    f1_scores: list[float] = []
    numeric_checks = 0
    numeric_matches = 0

    for idx, rec in enumerate(records, start=1):
        question, reference = _extract_eval_question_answer(rec)
        if not question or not reference:
            continue
        prediction = chat_completion_text(
            question,
            config,
            system_prompt=(
                "Answer the user question accurately and concisely. "
                "Preserve exact numbers and technical specifications."
            ),
            timeout=timeout,
            max_tokens=512,
        ).strip()

        f1 = _token_f1(prediction, reference)
        f1_scores.append(f1)

        ref_nums = extract_numeric_tokens(reference)
        pred_nums = extract_numeric_tokens(prediction)
        num_ok: bool | None = None
        if ref_nums:
            numeric_checks += 1
            num_ok = ref_nums.issubset(pred_nums)
            if num_ok:
                numeric_matches += 1

        per_sample.append(
            {
                "index": idx,
                "question": question,
                "reference": reference,
                "prediction": prediction,
                "token_f1": f1,
                "numeric_match": num_ok,
            }
        )

    evaluated_count = len(per_sample)
    mean_f1 = round(sum(f1_scores) / evaluated_count, 4) if evaluated_count else 0.0
    numeric_acc = (
        round(numeric_matches / numeric_checks, 4) if numeric_checks > 0 else None
    )

    summary: dict[str, Any] = {
        "evaluation_mode": "live_endpoint_eval",
        "preset": config.preset,
        "model": config.model,
        "eval_file": eval_path.name,
        "evaluated_samples": evaluated_count,
        "mean_token_f1": mean_f1,
        "numeric_exact_match_accuracy": numeric_acc,
        "numeric_checked_samples": numeric_checks,
        "results": per_sample,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "live_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
