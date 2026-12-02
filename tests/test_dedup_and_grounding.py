"""Tests for resilient QA JSON parsing, bilingual dedup, grounding, and SFT formatting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pdftoqa.filters import (
    curate_qa_pairs,
    is_refusal_answer,
    verify_grounding,
)
from pdftoqa.formatter import (
    DEFAULT_SYSTEM_PROMPT,
    format_qa_record,
    read_jsonl,
    split_train_eval,
    write_jsonl,
)
from pdftoqa.llm_client import parse_qa_json

REPO_ROOT = Path(__file__).resolve().parents[1]
KO_CHUNKS_PATH = REPO_ROOT / "examples" / "sample_ko_chunks.json"

EN_SAMPLE_CHUNK = (
    "Section 1: Air-Gapped Network Isolation & Loopback Policy. "
    "All local inference endpoints must bind exclusively to the IPv4 loopback address "
    "127.0.0.1 rather than 0.0.0.0. Standard local ports are Ollama 11434, Apple Silicon "
    "MLX 8080, and vLLM 8000 for local serving. The link-local cloud metadata CIDR "
    "169.254.0.0/16 is blocked at both client and firewall layers. Starter QLoRA uses "
    "LoRA rank r=16, lora_alpha=32, learning rate 2e-4, and an 80% train / 20% eval split."
)


def _load_ko_chunks_by_id() -> dict[str, str]:
    raw = json.loads(KO_CHUNKS_PATH.read_text(encoding="utf-8"))
    return {item["chunk_id"]: item["text"] for item in raw}


# ---------------------------------------------------------------------------
# parse_qa_json
# ---------------------------------------------------------------------------


def test_parse_qa_json_fenced_block_with_prose_and_trailing_comma() -> None:
    raw = (
        "Here are the extracted pairs:\n"
        "```json\n"
        "[\n"
        '  {"question": "What port does Ollama use?", "answer": "Ollama uses port 11434."},\n'
        '  {"question": "What CIDR is blocked?", "answer": "169.254.0.0/16 is blocked."},\n'
        "]\n"
        "```\n"
        "Done."
    )
    parsed = parse_qa_json(raw)
    assert parsed == [
        {"question": "What port does Ollama use?", "answer": "Ollama uses port 11434."},
        {"question": "What CIDR is blocked?", "answer": "169.254.0.0/16 is blocked."},
    ]


def test_parse_qa_json_plain_array() -> None:
    raw = json.dumps(
        [
            {"question": "What is the train split?", "answer": "The train split is 80%."},
            {"question": "What is the eval split?", "answer": "The eval split is 20%."},
        ]
    )
    parsed = parse_qa_json(raw)
    assert len(parsed) == 2
    assert parsed[0]["question"] == "What is the train split?"
    assert parsed[1]["answer"] == "The eval split is 20%."


def test_parse_qa_json_comma_separated_objects_without_brackets() -> None:
    raw = (
        '{"question": "Which loopback IP is required?", "answer": "Bind to 127.0.0.1."},\n'
        '{"question": "What port does vLLM use?", "answer": "vLLM listens on port 8000."}'
    )
    parsed = parse_qa_json(raw)
    assert len(parsed) == 2
    assert parsed[0]["answer"] == "Bind to 127.0.0.1."
    assert parsed[1]["answer"] == "vLLM listens on port 8000."


def test_parse_qa_json_jsonl_and_uppercase_keys() -> None:
    raw_jsonl = (
        '{"QUESTION": "What port does MLX use?", "ANSWER": "MLX listens on port 8080."}\n'
        '{"QUESTION": "What is the learning rate?", "ANSWER": "The learning rate is 2e-4."}\n'
    )
    parsed = parse_qa_json(raw_jsonl)
    assert parsed == [
        {"question": "What port does MLX use?", "answer": "MLX listens on port 8080."},
        {"question": "What is the learning rate?", "answer": "The learning rate is 2e-4."},
    ]


@pytest.mark.parametrize(
    "malformed",
    [
        "",
        "   \n\t  ",
        "No JSON objects are present here at all.",
        '[{"question": "Missing answer only"}]',
        '{"question": "", "answer": "Empty question"}',
        "{broken json: [1, 2, 3",
    ],
)
def test_parse_qa_json_gracefully_handles_malformed_input(malformed: str) -> None:
    assert parse_qa_json(malformed) == []


# ---------------------------------------------------------------------------
# Deduplication (EN + KO)
# ---------------------------------------------------------------------------


def test_dedup_english_collapses_exact_and_near_duplicates_keeping_higher_grounded() -> None:
    chunks_by_id = {"en-001": EN_SAMPLE_CHUNK}
    qa_pairs = [
        # Weaker-grounded copy listed first for exact duplicate
        {
            "chunk_id": "en-001",
            "question": "Which loopback address must local inference endpoints bind to?",
            "answer": "Endpoints bind to 127.0.0.1 rather than general interfaces.",
        },
        # Stronger-grounded exact duplicate (different casing/whitespace) listed second
        {
            "chunk_id": "en-001",
            "question": "  which loopback address must local inference endpoints bind to? ",
            "answer": (
                "All local inference endpoints must bind exclusively to the IPv4 loopback "
                "address 127.0.0.1 rather than 0.0.0.0."
            ),
        },
        # Weaker-grounded copy listed first for near duplicate
        {
            "chunk_id": "en-001",
            "question": "What standard local ports are allocated for Ollama, MLX, and vLLM?",
            "answer": "Ports are Ollama 11434, MLX 8080, and vLLM 8000 for local use.",
        },
        # Stronger-grounded near-duplicate paraphrase listed second
        {
            "chunk_id": "en-001",
            "question": "Which standard local ports are allocated for Ollama, MLX, and vLLM?",
            "answer": (
                "Standard local ports are Ollama 11434, Apple Silicon MLX 8080, and vLLM 8000."
            ),
        },
        # Distinct third QA pair
        {
            "chunk_id": "en-001",
            "question": "What link-local cloud metadata CIDR is blocked?",
            "answer": (
                "The link-local cloud metadata CIDR 169.254.0.0/16 is blocked at both "
                "client and firewall layers."
            ),
        },
    ]

    outcome = curate_qa_pairs(qa_pairs, chunks_by_id, dedup_threshold=0.78, min_grounding=0.45)

    assert len(outcome.verified) == 3
    assert outcome.stats["exact_duplicates_removed"] == 1
    assert outcome.stats["near_duplicates_removed"] == 1
    assert outcome.stats["duplicate_rate_verified"] == 0.0
    assert sorted(r["rejection_reasons"][-1] for r in outcome.rejected) == [
        "exact_duplicate",
        "near_duplicate",
    ]

    # Verify the higher-grounded candidate survived both duplicate collisions.
    loopback_kept = next(
        rec for rec in outcome.verified if "loopback" in rec["question"].lower()
    )
    assert "exclusively to the IPv4 loopback address 127.0.0.1" in loopback_kept["answer"]

    ports_kept = next(rec for rec in outcome.verified if "ports" in rec["question"].lower())
    assert "Apple Silicon MLX 8080" in ports_kept["answer"]


def test_dedup_korean_sample_chunks_keeps_higher_grounded_candidate() -> None:
    ko_chunks = _load_ko_chunks_by_id()
    qa_pairs = [
        # Weaker-grounded Korean candidate first (exact dup collision)
        {
            "chunk_id": "ko-airgap-001",
            "question": "폐쇄망 환경의 로컬 LLM 추론 엔드포인트는 어느 주소에 바인딩해야 합니까?",
            "answer": (
                "로컬 LLM 엔드포인트는 루프백 주소 127.0.0.1에 바인딩하며 "
                "외부 접속을 막습니다."
            ),
        },
        # Stronger-grounded exact duplicate second
        {
            "chunk_id": "ko-airgap-001",
            "question": "폐쇄망 환경의 로컬 LLM 추론 엔드포인트는 어느 주소에 바인딩해야 합니까?",
            "answer": (
                "폐쇄망 환경의 로컬 LLM 추론 엔드포인트는 반드시 IPv4 루프백 주소 "
                "127.0.0.1에만 바인딩해야 하며 외부 인터넷 접속은 전면 차단합니다."
            ),
        },
        # Weaker-grounded Korean candidate first (near-dup collision)
        {
            "chunk_id": "ko-airgap-002",
            "question": (
                "QA 데이터 중복 제거 및 원문 근거 검증 기준에서 문서 청킹의 최대 길이와 "
                "겹침 기준은 무엇입니까?"
            ),
            "answer": "문서 청킹은 최대 1800자, 겹침 200자, 최소 120자 기준으로 나눕니다.",
        },
        # Stronger-grounded Korean near-duplicate paraphrase second
        {
            "chunk_id": "ko-airgap-002",
            "question": (
                "QA 데이터 중복 제거 및 원문 근거 검증 기준에서 문서 청킹의 최대 길이와 "
                "겹침 기준은 무엇인가요?"
            ),
            "answer": (
                "문서 청킹은 최대 1800자, 겹침 200자, 최소 120자 기준으로 수행하며 "
                "수집 전 고객 PII를 제거하고 청크별 SHA-256 해시를 기록합니다."
            ),
        },
        # Distinct third Korean QA from ko-airgap-003
        {
            "chunk_id": "ko-airgap-003",
            "question": "권장 입문 QLoRA 설정의 주요 하이퍼파라미터는 무엇입니까?",
            "answer": (
                "권장 입문 QLoRA 설정은 LoRA rank r=16, lora_alpha=32, lora_dropout=0.05, "
                "학습률 2e-4, 최대 시퀀스 길이 4096입니다."
            ),
        },
    ]

    outcome = curate_qa_pairs(qa_pairs, ko_chunks, dedup_threshold=0.78, min_grounding=0.45)

    assert len(outcome.verified) == 3
    assert outcome.stats["exact_duplicates_removed"] == 1
    assert outcome.stats["near_duplicates_removed"] == 1
    assert sorted(r["rejection_reasons"][-1] for r in outcome.rejected) == [
        "exact_duplicate",
        "near_duplicate",
    ]

    ko_chunk1_kept = next(rec for rec in outcome.verified if rec["chunk_id"] == "ko-airgap-001")
    assert "IPv4 루프백 주소 127.0.0.1에만" in ko_chunk1_kept["answer"]

    ko_chunk2_kept = next(rec for rec in outcome.verified if rec["chunk_id"] == "ko-airgap-002")
    assert "SHA-256 해시를 기록합니다" in ko_chunk2_kept["answer"]


# ---------------------------------------------------------------------------
# Source-grounding verification (EN + KO)
# ---------------------------------------------------------------------------


def test_grounding_passes_for_supported_en_and_ko_with_agglutinative_particles() -> None:
    en_res = verify_grounding(
        {
            "question": "What QLoRA hyperparameters and split ratio are recommended?",
            "answer": (
                "Starter QLoRA uses LoRA rank r=16, lora_alpha=32, learning rate 2e-4, "
                "and an 80% train and 20% eval split."
            ),
        },
        EN_SAMPLE_CHUNK,
    )
    assert en_res.verified is True
    assert en_res.numeric_fidelity is True
    assert en_res.grounding_score >= 0.70
    assert en_res.rejection_reasons == []

    ko_chunks = _load_ko_chunks_by_id()
    # Uses varied Korean trailing particles (-에서는, -으로는, -에서만, -까지 등)
    ko_res = verify_grounding(
        {
            "question": "폐쇄망에서 표준 로컬 포트와 메타데이터 차단 정책은 무엇입니까?",
            "answer": (
                "폐쇄망에서는 Ollama 11434, Apple Silicon MLX 8080, vLLM 8000 포트로 "
                "고정하며 클라우드 메타데이터 대역 169.254.0.0/16은 방화벽에서 차단합니다."
            ),
        },
        ko_chunks["ko-airgap-001"],
    )
    assert ko_res.verified is True
    assert ko_res.numeric_fidelity is True
    assert ko_res.grounding_score >= 0.60
    assert ko_res.rejection_reasons == []


@pytest.mark.parametrize(
    ("qa", "chunk_text", "expected_missing"),
    [
        (
            {
                "question": "What port does Ollama listen on?",
                "answer": "Standard local ports include Ollama on port 9999 and vLLM 8000.",
            },
            EN_SAMPLE_CHUNK,
            "ungrounded_number:9999",
        ),
        (
            {
                "question": "What train/eval split ratio is used?",
                "answer": "Starter QLoRA uses a 95% train and 20% eval split.",
            },
            EN_SAMPLE_CHUNK,
            "ungrounded_number:95%",
        ),
        (
            {
                "question": "What LoRA rank is recommended?",
                "answer": "Starter QLoRA uses LoRA rank r=64 and lora_alpha=32.",
            },
            EN_SAMPLE_CHUNK,
            "ungrounded_number:64",
        ),
    ],
)
def test_grounding_rejects_english_numeric_hallucinations(
    qa: dict[str, str],
    chunk_text: str,
    expected_missing: str,
) -> None:
    res = verify_grounding(qa, chunk_text)
    assert res.verified is False
    assert res.numeric_fidelity is False
    assert expected_missing in res.rejection_reasons


def test_grounding_rejects_korean_numeric_hallucinations() -> None:
    ko_chunks = _load_ko_chunks_by_id()
    res = verify_grounding(
        {
            "question": "권장 입문 QLoRA 설정의 LoRA rank와 분할 비율은 무엇입니까?",
            "answer": (
                "권장 입문 QLoRA 설정은 LoRA rank r=64, lora_alpha=32이며 "
                "학습 90%와 검증 20%로 분할합니다."
            ),
        },
        ko_chunks["ko-airgap-003"],
    )
    assert res.verified is False
    assert res.numeric_fidelity is False
    assert "ungrounded_number:64" in res.rejection_reasons
    assert "ungrounded_number:90%" in res.rejection_reasons


def test_grounding_rejects_en_and_ko_refusal_answers() -> None:
    en_refusal = "This detail is not mentioned in the context."
    assert is_refusal_answer(en_refusal) is True
    en_res = verify_grounding(
        {"question": "What external vendor SLA applies?", "answer": en_refusal},
        EN_SAMPLE_CHUNK,
    )
    assert en_res.verified is False
    assert en_res.is_refusal is True
    assert "refusal_or_non_answer" in en_res.rejection_reasons

    ko_chunks = _load_ko_chunks_by_id()
    ko_refusal = "제공된 문서에는 해당 내용이 제시되어 있지 않습니다."
    assert is_refusal_answer(ko_refusal) is True
    ko_res = verify_grounding(
        {"question": "외부 공급업체 연락처는 무엇입니까?", "answer": ko_refusal},
        ko_chunks["ko-airgap-001"],
    )
    assert ko_res.verified is False
    assert ko_res.is_refusal is True
    assert "refusal_or_non_answer" in ko_res.rejection_reasons


def test_grounding_rejects_off_topic_ungrounded_and_trivial_or_echo_answers() -> None:
    off_topic = verify_grounding(
        {
            "question": "How do alpine cider cellars ferment orchard blossoms?",
            "answer": (
                "Alpine cider cellars exclusively ferment wild orchard blossoms inside "
                "cedar barrels stored beneath glacial granite vaults."
            ),
        },
        EN_SAMPLE_CHUNK,
    )
    assert off_topic.verified is False
    assert "low_grounding_score" in off_topic.rejection_reasons

    trivial_short = verify_grounding(
        {"question": "What port does Ollama use?", "answer": "11434."},
        EN_SAMPLE_CHUNK,
    )
    assert trivial_short.verified is False
    assert trivial_short.is_trivial is True
    assert "trivial_or_echo_answer" in trivial_short.rejection_reasons

    echo_answer = verify_grounding(
        {
            "question": "Local inference endpoints bind to 127.0.0.1.",
            "answer": "Local inference endpoints bind to 127.0.0.1.",
        },
        EN_SAMPLE_CHUNK,
    )
    assert echo_answer.verified is False
    assert echo_answer.is_trivial is True
    assert "trivial_or_echo_answer" in echo_answer.rejection_reasons


# ---------------------------------------------------------------------------
# formatter.py
# ---------------------------------------------------------------------------


def test_formatter_alpaca_and_chatml_messages_schemas(tmp_path: Path) -> None:
    qa = {
        "question": "Which loopback IP must local servers bind to?",
        "answer": "Local servers must bind to 127.0.0.1 only.",
        "chunk_id": "chunk-0001",
        "grounding_score": 0.92,
    }

    alpaca = format_qa_record(qa, fmt="alpaca")
    assert alpaca == {
        "instruction": qa["question"],
        "input": "",
        "output": qa["answer"],
    }

    messages = format_qa_record(qa, fmt="messages")
    assert messages == {
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": qa["question"]},
            {"role": "assistant", "content": qa["answer"]},
        ]
    }

    custom_chatml = format_qa_record(
        qa,
        fmt="chatml",
        system_prompt="Air-gapped domain expert.",
        include_metadata=True,
    )
    assert custom_chatml["messages"][0]["content"] == "Air-gapped domain expert."
    assert custom_chatml["metadata"]["chunk_id"] == "chunk-0001"
    assert custom_chatml["metadata"]["grounding_score"] == 0.92

    with pytest.raises(ValueError, match="Unsupported dataset format"):
        format_qa_record(qa, fmt="unknown-schema")

    # Round-trip UTF-8 JSONL persistence with Korean characters.
    jsonl_path = tmp_path / "formatted.jsonl"
    ko_record = format_qa_record(
        {"question": "루프백 주소는?", "answer": "127.0.0.1입니다."},
        fmt="messages",
    )
    write_jsonl([alpaca, ko_record], jsonl_path)
    assert read_jsonl(jsonl_path) == [alpaca, ko_record]


def test_split_train_eval_group_by_chunk_prevents_chunk_leakage() -> None:
    items = [
        {
            "chunk_id": f"chunk-{chunk_idx:04d}",
            "question": f"Question {q_idx} for chunk {chunk_idx}?",
            "answer": f"Grounded answer {q_idx} from chunk {chunk_idx}.",
        }
        for chunk_idx in range(1, 6)
        for q_idx in range(1, 5)
    ]

    for seed in range(10):
        train_items, eval_items = split_train_eval(
            items,
            eval_ratio=0.25,
            seed=seed,
            group_by_chunk=True,
        )
        assert len(train_items) > 0
        assert len(eval_items) > 0
        assert len(train_items) + len(eval_items) == len(items)

        train_chunks = {item["chunk_id"] for item in train_items}
        eval_chunks = {item["chunk_id"] for item in eval_items}
        assert train_chunks.isdisjoint(eval_chunks), f"Chunk leakage detected for seed={seed}"

    # Deterministic repeatability for identical seed
    train_a, eval_a = split_train_eval(items, eval_ratio=0.25, seed=42, group_by_chunk=True)
    train_b, eval_b = split_train_eval(items, eval_ratio=0.25, seed=42, group_by_chunk=True)
    assert train_a == train_b
    assert eval_a == eval_b


def test_numeric_tokens_followed_by_sentence_period_are_verified() -> None:
    from pdftoqa.filters import extract_numeric_tokens

    assert "8000" in extract_numeric_tokens("vLLM listens on port 8000.")
    assert "127.0.0.1" in extract_numeric_tokens("Endpoints bind to 127.0.0.1.")
    assert "4096" in extract_numeric_tokens("Maximum sequence length is 4096.")

    # Hallucinated trailing-period port must be rejected even at end of sentence.
    res = verify_grounding(
        {
            "question": "Which port does vLLM listen on?",
            "answer": "vLLM listens on port 9999.",
        },
        EN_SAMPLE_CHUNK,
    )
    assert res.verified is False
    assert res.numeric_fidelity is False
    assert "ungrounded_number:9999" in res.rejection_reasons

