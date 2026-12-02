"""Air-gapped, local-first PDF to verified QA and LoRA dataset curation pipeline."""

from __future__ import annotations

from pdftoqa.eval_pipeline import render_before_after_chart, run_live_eval, run_offline_eval
from pdftoqa.filters import (
    CurationOutcome,
    GroundingResult,
    char_ngram_jaccard,
    curate_qa_pairs,
    extract_content_tokens,
    extract_numeric_tokens,
    is_refusal_answer,
    normalize_text,
    qa_similarity,
    verify_grounding,
)
from pdftoqa.formatter import (
    DEFAULT_SYSTEM_PROMPT,
    format_qa_record,
    read_jsonl,
    split_train_eval,
    write_jsonl,
)
from pdftoqa.llm_client import (
    build_qa_prompt,
    chat_completion_text,
    generate_qa_for_chunk,
    parse_qa_json,
)
from pdftoqa.pdf_ingest import (
    DocumentChunk,
    extract_chunks_from_pdf,
    load_chunks,
    save_chunks,
)
from pdftoqa.presets import (
    PRESETS,
    ProviderPreset,
    ResolvedProviderConfig,
    SSRFValidationError,
    list_presets,
    resolve_provider_config,
    validate_endpoint_url,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CurationOutcome",
    "DEFAULT_SYSTEM_PROMPT",
    "DocumentChunk",
    "GroundingResult",
    "PRESETS",
    "ProviderPreset",
    "ResolvedProviderConfig",
    "SSRFValidationError",
    "build_qa_prompt",
    "char_ngram_jaccard",
    "chat_completion_text",
    "curate_qa_pairs",
    "extract_chunks_from_pdf",
    "extract_content_tokens",
    "extract_numeric_tokens",
    "format_qa_record",
    "generate_qa_for_chunk",
    "is_refusal_answer",
    "list_presets",
    "load_chunks",
    "normalize_text",
    "parse_qa_json",
    "qa_similarity",
    "read_jsonl",
    "render_before_after_chart",
    "resolve_provider_config",
    "run_live_eval",
    "run_offline_eval",
    "save_chunks",
    "split_train_eval",
    "validate_endpoint_url",
    "verify_grounding",
    "write_jsonl",
]
