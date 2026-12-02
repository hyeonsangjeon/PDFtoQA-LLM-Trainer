"""End-to-end tests for PDF ingestion, pdftoqa CLI, offline eval, and processing_local."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pdftoqa.cli import main as cli_main
from pdftoqa.formatter import read_jsonl
from pdftoqa.pdf_ingest import (
    compute_sha256,
    extract_chunks_from_pdf,
    load_chunks,
    save_chunks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = REPO_ROOT / "examples" / "sample_airgap_handbook.pdf"
COMMITTED_CHUNKS = REPO_ROOT / "examples" / "chunks.json"
COMMITTED_EVAL_SUMMARY = REPO_ROOT / "eval" / "results" / "offline_eval_summary.json"
PROCESSING_LOCAL_SCRIPT = REPO_ROOT / "pdf_qa_extraction" / "processing_local.py"


def test_extract_chunks_from_sample_pdf_is_deterministic_with_hashes(tmp_path: Path) -> None:
    chunks_first = extract_chunks_from_pdf(SAMPLE_PDF)
    chunks_second = extract_chunks_from_pdf(SAMPLE_PDF)

    assert len(chunks_first) == 4
    assert [c.to_dict() for c in chunks_first] == [c.to_dict() for c in chunks_second]

    expected_headings = [
        "Section 1: Air-Gapped Network Isolation & Loopback Policy",
        "Section 2: Document Ingestion & Chunking Standards",
        "Section 3: QA Curation, Deduplication & Grounding Thresholds",
        "Section 4: LoRA Fine-Tuning & Quantized Serving Handoff",
    ]
    assert [c.heading for c in chunks_first] == expected_headings
    assert [c.chunk_id for c in chunks_first] == [
        "chunk-0001",
        "chunk-0002",
        "chunk-0003",
        "chunk-0004",
    ]

    for chunk in chunks_first:
        assert len(chunk.sha256) == 64
        assert chunk.sha256 == compute_sha256(chunk.text)
        assert chunk.source_file == "sample_airgap_handbook.pdf"

    committed = load_chunks(COMMITTED_CHUNKS)
    assert [c.sha256 for c in chunks_first] == [c.sha256 for c in committed]

    # Round-trip save_chunks / load_chunks into tmp_path
    saved_path = save_chunks(chunks_first, tmp_path / "chunks_roundtrip.json")
    reloaded = load_chunks(saved_path)
    assert [c.to_dict() for c in reloaded] == [c.to_dict() for c in chunks_first]


def test_cli_presets_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["presets"]) == 0
    text_out = capsys.readouterr().out
    for preset_name in ("ollama", "mlx", "vllm", "mock", "bedrock", "openai-compat"):
        assert preset_name in text_out

    assert cli_main(["presets", "--json"]) == 0
    json_payload = json.loads(capsys.readouterr().out)
    assert isinstance(json_payload, list)
    assert {entry["name"] for entry in json_payload} == {
        "ollama",
        "mlx",
        "vllm",
        "mock",
        "bedrock",
        "openai-compat",
    }


def test_cli_demo_end_to_end_outputs_verified_and_sft_datasets(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo_out"
    rc = cli_main(
        [
            "demo",
            "--pdf",
            str(SAMPLE_PDF),
            "--output-dir",
            str(demo_dir),
        ]
    )
    assert rc == 0

    verified_path = demo_dir / "qa_pairs_verified.jsonl"
    alpaca_path = demo_dir / "train_data.jsonl"
    messages_path = demo_dir / "train_messages.jsonl"
    chunks_path = demo_dir / "chunks.json"

    for artifact in (verified_path, alpaca_path, messages_path, chunks_path):
        assert artifact.is_file()
        assert artifact.stat().st_size > 0

    verified_rows = read_jsonl(verified_path)
    alpaca_rows = read_jsonl(alpaca_path)
    messages_rows = read_jsonl(messages_path)

    assert len(verified_rows) > 0
    assert len(alpaca_rows) == len(verified_rows)
    assert len(messages_rows) == len(verified_rows)

    for row in verified_rows:
        assert row["verified"] is True
        assert row["numeric_fidelity"] is True
        assert row["grounding_score"] >= 0.45
        assert "mock_label" not in row

    for row in alpaca_rows:
        assert set(row.keys()) == {"instruction", "input", "output"}
        assert row["instruction"]
        assert row["output"]
        assert row["input"] == ""

    for row in messages_rows:
        assert "messages" in row
        roles = [msg["role"] for msg in row["messages"]]
        assert roles == ["system", "user", "assistant"]


def test_cli_eval_offline_matches_committed_schema_and_writes_png(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_out"
    chart_path = tmp_path / "eval_out" / "eval_before_after.png"

    rc = cli_main(
        [
            "eval",
            "--mode",
            "offline",
            "--pdf",
            str(SAMPLE_PDF),
            "--output-dir",
            str(eval_dir),
            "--chart-out",
            str(chart_path),
        ]
    )
    assert rc == 0

    summary_path = eval_dir / "offline_eval_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    committed = json.loads(COMMITTED_EVAL_SUMMARY.read_text(encoding="utf-8"))

    assert set(summary.keys()) == set(committed.keys())
    assert summary == committed
    assert summary["evaluation_mode"] == "deterministic_offline_curation_eval"
    assert summary["live_gpu_lora_training"] == "not_executed_in_offline_ci"
    assert summary["chunks_extracted"] == 4

    before = summary["metrics_before_raw"]
    after = summary["metrics_after_curated"]
    assert after["grounding_pass_rate_pct"] > before["grounding_pass_rate_pct"]
    assert after["numeric_fidelity_pct"] > before["numeric_fidelity_pct"]
    assert after["unique_non_duplicate_rate_pct"] > before["unique_non_duplicate_rate_pct"]
    assert after["clean_non_refusal_rate_pct"] > before["clean_non_refusal_rate_pct"]
    assert summary["mean_grounding_score"]["verified"] > summary["mean_grounding_score"]["raw"]

    assert chart_path.is_file()
    chart_bytes = chart_path.read_bytes()
    assert len(chart_bytes) > 1000
    assert chart_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_cli_extract_filter_format_chain_and_ssrf_exit_code(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.json"
    raw_path = tmp_path / "raw.jsonl"
    verified_path = tmp_path / "verified.jsonl"
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"

    assert (
        cli_main(
            [
                "extract",
                "--pdf",
                str(SAMPLE_PDF),
                "--output",
                str(raw_path),
                "--chunks-out",
                str(chunks_path),
                "--preset",
                "mock",
                "--mock-inject-noise",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "filter",
                "--input",
                str(raw_path),
                "--chunks",
                str(chunks_path),
                "--output",
                str(verified_path),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "format",
                "--input",
                str(verified_path),
                "--output",
                str(train_path),
                "--eval-output",
                str(eval_path),
                "--format",
                "messages",
                "--include-metadata",
            ]
        )
        == 0
    )

    train_rows = read_jsonl(train_path)
    eval_rows = read_jsonl(eval_path)
    assert len(train_rows) > 0
    assert len(eval_rows) > 0
    train_chunks = {row["metadata"]["chunk_id"] for row in train_rows}
    eval_chunks = {row["metadata"]["chunk_id"] for row in eval_rows}
    assert train_chunks.isdisjoint(eval_chunks)

    # Attempting SSRF via CLI must return non-zero exit code 2.
    ssrf_rc = cli_main(
        [
            "extract",
            "--pdf",
            str(SAMPLE_PDF),
            "--output",
            str(tmp_path / "blocked.jsonl"),
            "--preset",
            "ollama",
            "--base-url",
            "http://169.254.169.254/latest/meta-data/",
        ]
    )
    assert ssrf_rc == 2


def test_processing_local_mock_dry_run_requires_zero_aws_credentials(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "local_verified.jsonl"
    chunks_json = tmp_path / "local_chunks.json"
    rejected_jsonl = tmp_path / "local_rejected.jsonl"

    # Strip any cloud/provider env vars to confirm 100% air-gapped execution.
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("AWS_", "OPENAI_", "PDFTOQA_", "HF_"))
    }

    proc = subprocess.run(
        [
            sys.executable,
            str(PROCESSING_LOCAL_SCRIPT),
            "--pdf",
            str(SAMPLE_PDF),
            "--output",
            str(out_jsonl),
            "--chunks-out",
            str(chunks_json),
            "--rejected-out",
            str(rejected_jsonl),
            "--preset",
            "mock",
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert out_jsonl.is_file()
    assert chunks_json.is_file()
    verified_rows = read_jsonl(out_jsonl)
    assert len(verified_rows) > 0
    assert all(row["verified"] is True for row in verified_rows)
    assert len(load_chunks(chunks_json)) == 4
