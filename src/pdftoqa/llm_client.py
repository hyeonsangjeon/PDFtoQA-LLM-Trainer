"""LLM extraction client: offline mock, SSRF-guarded OpenAI-compat, and optional Bedrock."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from pdftoqa.filters import extract_numeric_tokens, normalize_text
from pdftoqa.pdf_ingest import DocumentChunk
from pdftoqa.presets import ResolvedProviderConfig, SSRFValidationError, validate_endpoint_url

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_HANGUL_RE = re.compile(r"[가-힣]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+")
_SCALAR_NUM_RE = re.compile(
    r"(?<![0-9A-Za-z_.])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![0-9./eE])"
)

_DEFAULT_SYSTEM_PROMPT = (
    "You are a precise domain dataset curator. Extract strictly source-grounded "
    "question-answer pairs from the given context and return only a valid JSON array."
)

_OFF_TOPIC_HALLUCINATIONS: tuple[tuple[str, str], ...] = (
    (
        "What maritime acoustic beacon protocol governs equatorial cargo routing?",
        "Equatorial cargo routing relies on geostationary acoustic relays coordinated "
        "by harbor dispatchers across coastal shipping lanes.",
    ),
    (
        "Which botanical fermentation yeast strain is used for alpine cider aging?",
        "Alpine cider cellars exclusively ferment wild orchard blossoms inside cedar "
        "barrels stored beneath glacial granite vaults.",
    ),
    (
        "How do lunar greenhouse hydroponic vents regulate basalt dust filtration?",
        "Basalt dust filtration inside lunar greenhouses depends on electrostatic silk "
        "membranes refreshed during each orbital sunrise.",
    ),
    (
        "What orchestral brass tuning standard applies to baroque trumpet ensembles?",
        "Baroque trumpet ensembles calibrate natural harmonic crooks against "
        "hand-hammered copper bells tuned for cathedral acoustics.",
    ),
    (
        "Which pelagic sonar frequency maps migratory tuna corridors in coral atolls?",
        "Migratory tuna corridors are charted by autonomous solar gliders emitting "
        "narrowband acoustic chirps above volcanic seamounts.",
    ),
    (
        "How do medieval parchment ateliers prepare walnut gall ink for illuminated folios?",
        "Parchment ateliers steep crushed oak galls with rainwater and gum arabic until "
        "the iron-tannate suspension darkens cleanly.",
    ),
)


class _SSRFGuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate redirect targets against the loopback/SSRF policy before following."""

    def __init__(self, *, allow_remote: bool) -> None:
        super().__init__()
        self._allow_remote = allow_remote

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_endpoint_url(newurl, allow_remote=self._allow_remote)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _normalize_qa_item(obj: Any) -> dict[str, str] | None:
    """Normalize a single parsed dict into {'question': ..., 'answer': ...} if valid."""
    if not isinstance(obj, dict):
        return None
    lowered = {str(k).strip().lower(): v for k, v in obj.items()}
    raw_q = lowered.get("question")
    raw_a = lowered.get("answer")
    if not isinstance(raw_q, str) or not isinstance(raw_a, str):
        return None
    question = raw_q.strip()
    answer = raw_a.strip()
    if not question or not answer:
        return None
    return {"question": question, "answer": answer}


def _collect_qa_from_parsed(parsed: Any) -> list[dict[str, str]]:
    """Extract normalized QA dicts from a decoded JSON structure."""
    items: list[dict[str, str]] = []
    if isinstance(parsed, list):
        for elem in parsed:
            norm = _normalize_qa_item(elem)
            if norm is not None:
                items.append(norm)
    elif isinstance(parsed, dict):
        direct = _normalize_qa_item(parsed)
        if direct is not None:
            items.append(direct)
        else:
            for key in ("qa_pairs", "items", "questions", "data", "pairs"):
                nested = parsed.get(key)
                if isinstance(nested, list):
                    for elem in nested:
                        norm = _normalize_qa_item(elem)
                        if norm is not None:
                            items.append(norm)
                    if items:
                        break
    return items


def _try_parse_candidate(candidate: str) -> list[dict[str, str]]:
    """Attempt multiple resilient JSON parsing strategies on a candidate text slice."""
    text = candidate.strip()
    if not text:
        return []

    cleaned = _TRAILING_COMMA_RE.sub(r"\1", text)

    # Strategy 1: direct JSON (array or single object or wrapper dict).
    try:
        parsed = json.loads(cleaned)
        found = _collect_qa_from_parsed(parsed)
        if found:
            return found
    except json.JSONDecodeError:
        pass

    # Strategy 2: comma-separated objects without outer brackets: {...}, {...}
    wrapped = f"[{cleaned.rstrip(',')}]"
    wrapped = _TRAILING_COMMA_RE.sub(r"\1", wrapped)
    try:
        parsed = json.loads(wrapped)
        found = _collect_qa_from_parsed(parsed)
        if found:
            return found
    except json.JSONDecodeError:
        pass

    # Strategy 3: newline-delimited JSON objects (JSONL).
    jsonl_items: list[dict[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip().rstrip(",")
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(_TRAILING_COMMA_RE.sub(r"\1", stripped))
        except json.JSONDecodeError:
            continue
        norm = _normalize_qa_item(obj)
        if norm is not None:
            jsonl_items.append(norm)
    if jsonl_items:
        return jsonl_items

    # Strategy 4: scan embedded JSON objects/arrays via JSONDecoder.raw_decode.
    decoder = json.JSONDecoder()
    scanned: list[dict[str, str]] = []
    pos = 0
    length = len(cleaned)
    while pos < length:
        next_obj = cleaned.find("{", pos)
        next_arr = cleaned.find("[", pos)
        starts = [idx for idx in (next_obj, next_arr) if idx != -1]
        if not starts:
            break
        start = min(starts)
        try:
            decoded, end_pos = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        scanned.extend(_collect_qa_from_parsed(decoded))
        pos = max(end_pos, start + 1)

    return scanned


def parse_qa_json(raw_text: str) -> list[dict[str, str]]:
    """Resiliently parse LLM QA JSON output across fenced, array, object-list, and JSONL forms."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return []

    fenced_blocks = _FENCE_RE.findall(raw_text)
    if fenced_blocks:
        collected: list[dict[str, str]] = []
        for block in fenced_blocks:
            collected.extend(_try_parse_candidate(block))
        if collected:
            return collected

    return _try_parse_candidate(raw_text)


def build_qa_prompt(
    context: str,
    domain: str,
    num_questions: int,
    language: str = "auto",
) -> str:
    """Build a strict source-grounding QA extraction prompt for local or cloud LLMs."""
    lang_key = language.strip().lower()
    if lang_key == "ko":
        lang_instruction = "Write every question and answer in natural Korean."
    elif lang_key == "en":
        lang_instruction = "Write every question and answer in clear, concise English."
    else:
        lang_instruction = (
            "Match the primary language of the context (English for English passages, "
            "Korean for Korean passages)."
        )

    return (
        f"You are an expert dataset curator in {domain}.\n"
        "Use ONLY the context enclosed below. Do not rely on any outside knowledge.\n"
        "---------------------\n"
        f"{context}\n"
        "---------------------\n"
        f"Generate exactly {num_questions} diverse, self-contained question-answer pairs "
        "that test concrete facts, policies, procedures, or numeric specifications "
        "from the context.\n"
        "Strict rules:\n"
        "1. Every answer must be a complete sentence directly supported by the context.\n"
        "2. Preserve all numbers, percentages, ports, units, dates, and identifiers verbatim.\n"
        "3. Do NOT invent unstated facts and do NOT generate unanswerable questions or "
        "refusals (such as 'not mentioned in the context').\n"
        "4. Avoid duplicate or paraphrased questions.\n"
        f"5. {lang_instruction}\n"
        '6. Respond ONLY with a valid JSON array using keys "question" and "answer":\n'
        '[{"question": "...", "answer": "..."}]'
    )


def _extract_factual_statements(chunk: DocumentChunk) -> list[str]:
    """Extract clean, complete factual statements from a chunk for deterministic mock QA."""
    heading_norm = normalize_text(chunk.heading)
    logical_blocks: list[str] = []
    current = ""

    for raw_line in chunk.text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if current:
                logical_blocks.append(current)
                current = ""
            continue

        is_bullet = stripped.startswith(("- ", "• ", "* "))
        cleaned = stripped.lstrip("-•* ").strip()
        cleaned_norm = normalize_text(cleaned)

        # Skip section titles, metadata banners, and sub-section labels.
        if (
            cleaned_norm == heading_norm
            or cleaned_norm.startswith("author ")
            or cleaned_norm in {"key operational specifications", "specifications"}
            or cleaned.startswith("Handbook (")
            or cleaned.startswith("AirGapOps Enterprise LLM Governance")
        ):
            if current:
                logical_blocks.append(current)
                current = ""
            continue

        if is_bullet:
            if current:
                logical_blocks.append(current)
            current = cleaned
            continue

        if not current:
            current = cleaned
        elif current.endswith((".", "!", "?", "。")):
            logical_blocks.append(current)
            current = cleaned
        else:
            current = f"{current} {cleaned}"

    if current:
        logical_blocks.append(current)

    candidates: list[str] = []
    for block in logical_blocks:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
        if len(sentences) > 1:
            candidates.extend(sentences)
        else:
            candidates.append(block)

    # Keep informative statements, preserving order while dropping near-identical lines.
    informative: list[str] = []
    seen_norm: set[str] = set()
    for stmt in candidates:
        norm = normalize_text(stmt)
        if len(norm) < 28 or norm in seen_norm:
            continue
        seen_norm.add(norm)
        informative.append(stmt)

    if not informative:
        fallback = " ".join(chunk.text.split())
        if fallback:
            informative.append(fallback[:300])

    # Prioritize complete key-value bullets and numeric specifications deterministically.
    indexed = list(enumerate(informative))
    indexed.sort(
        key=lambda pair: (
            0 if (":" in pair[1] and extract_numeric_tokens(pair[1])) else (
                1 if extract_numeric_tokens(pair[1]) else 2
            ),
            pair[0],
        )
    )
    return [stmt for _, stmt in indexed]


def _extract_statement_cue(statement: str) -> str:
    """Derive a concise topic cue from a factual statement for distinct question wording."""
    if ":" in statement:
        left = statement.split(":", 1)[0].strip()
        if 3 <= len(left) <= 65:
            return left

    words = statement.split()
    cue_words = words[: min(6, max(3, len(words) // 2))]
    return " ".join(cue_words).strip(" ,.;:!?")


def _format_mock_question(
    statement: str,
    heading: str,
    slot_idx: int,
    *,
    is_korean: bool,
) -> str:
    """Create a deterministic, distinct grounded question for a factual statement."""
    cue = _extract_statement_cue(statement)
    topic = heading.strip() or "the document"

    if is_korean:
        templates_ko = (
            f"{topic}에서 '{cue}'에 대한 기준은 무엇입니까?",
            f"{topic} 규정에 따르면 '{cue}'은 어떻게 정의되어 있습니까?",
            f"{topic} 기준으로 '{cue}'의 세부 요건을 설명해 주세요.",
            f"{topic} 문서에서 '{cue}'와 관련해 명시된 내용은 무엇입니까?",
        )
        return templates_ko[slot_idx % len(templates_ko)]

    templates_en = (
        f"In {topic}, what specification is defined for {cue}?",
        f"According to {topic}, what rule applies to {cue}?",
        f"How does {topic} describe the requirement for {cue}?",
        f"What concrete detail does {topic} state regarding {cue}?",
    )
    return templates_en[slot_idx % len(templates_en)]


def _mutate_number_outside_chunk(
    answer: str,
    chunk_text: str,
) -> tuple[str, bool]:
    """Mutate one numeric value in an answer so it is provably absent from chunk_text."""
    chunk_nums = extract_numeric_tokens(chunk_text)
    matches = list(_SCALAR_NUM_RE.finditer(answer))
    if not matches:
        return answer, False

    match = matches[0]
    raw_num = match.group(0).replace(",", "")
    is_float = "." in raw_num
    offset = 99
    while True:
        if is_float:
            mutated = f"{float(raw_num) + offset:.2f}".rstrip("0").rstrip(".")
        else:
            mutated = str(int(raw_num) + offset)
        if mutated not in chunk_nums and f"{mutated}%" not in chunk_nums:
            break
        offset += 37

    mutated_answer = answer[: match.start()] + mutated + answer[match.end() :]
    return mutated_answer, True


def _paraphrase_question_for_near_dup(question: str, is_korean: bool) -> str:
    """Produce a close paraphrase (different exact text, high char/token similarity)."""
    if is_korean:
        if question.endswith("무엇입니까?"):
            return question[:-6] + "무엇인가요?"
        if question.endswith("있습니까?"):
            return question[:-5] + "있나요?"
        return f"문서 기준에서 {question}"

    replacements = (
        ("what specification is defined for", "which specification is defined for"),
        ("what rule applies to", "which rule applies to"),
        ("How does ", "In what way does "),
        ("What concrete detail does ", "Which concrete detail does "),
    )
    for src, dst in replacements:
        if src in question:
            return question.replace(src, dst, 1)
    return f"Please clarify: {question}"


def _generate_mock_qa_for_chunk(
    chunk: DocumentChunk,
    *,
    num_questions: int,
    language: str,
    mock_inject_noise: bool,
) -> list[dict[str, Any]]:
    """Deterministically generate grounded QA pairs (and optional controlled failure modes)."""
    statements = _extract_factual_statements(chunk)
    is_korean = (
        language.strip().lower() == "ko"
        or (language.strip().lower() == "auto" and bool(_HANGUL_RE.search(chunk.text)))
    )

    clean_items: list[dict[str, Any]] = []
    for idx, stmt in enumerate(statements[: max(1, num_questions)]):
        question = _format_mock_question(stmt, chunk.heading, idx, is_korean=is_korean)
        answer = stmt if stmt.endswith((".", "!", "?", "다", "요")) else f"{stmt}."
        record: dict[str, Any] = {
            "question": question,
            "answer": answer,
            "chunk_id": chunk.chunk_id,
            "source_file": chunk.source_file,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
        }
        if mock_inject_noise:
            record["mock_label"] = "clean"
        clean_items.append(record)

    if not mock_inject_noise or not clean_items:
        return clean_items

    noisy_items: list[dict[str, Any]] = list(clean_items)
    chunk_seed = int(chunk.sha256[:8], 16)

    # 1) Exact duplicate of the first clean QA pair.
    exact_dup = dict(clean_items[0])
    exact_dup["mock_label"] = "exact_duplicate"
    noisy_items.append(exact_dup)

    # 2) Near-duplicate paraphrase of the second (or first) clean QA pair.
    near_base = clean_items[1] if len(clean_items) > 1 else clean_items[0]
    near_dup = dict(near_base)
    near_dup["question"] = _paraphrase_question_for_near_dup(
        near_base["question"],
        is_korean=is_korean,
    )
    near_dup["mock_label"] = "near_duplicate"
    noisy_items.append(near_dup)

    # 3) Numeric hallucination: mutate a real number from the chunk so it fails numeric fidelity.
    numeric_source = next(
        (item for item in clean_items if _SCALAR_NUM_RE.search(item["answer"])),
        None,
    )
    if numeric_source is not None:
        mutated_ans, ok = _mutate_number_outside_chunk(
            numeric_source["answer"],
            chunk.text,
        )
        if ok:
            noisy_items.append(
                {
                    "question": (
                        f"What exact numeric threshold is recorded in {chunk.heading} "
                        f"for item {chunk.chunk_id}?"
                    ),
                    "answer": mutated_ans,
                    "chunk_id": chunk.chunk_id,
                    "source_file": chunk.source_file,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "mock_label": "numeric_hallucination",
                }
            )
    else:
        # Chunk contained no scalar numbers: inject a clearly fabricated numeric claim.
        noisy_items.append(
            {
                "question": f"What numeric quota is mandated in {chunk.heading}?",
                "answer": (
                    f"According to {chunk.heading}, the mandatory ceiling is 7493 units "
                    "per cycle."
                ),
                "chunk_id": chunk.chunk_id,
                "source_file": chunk.source_file,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "mock_label": "numeric_hallucination",
            }
        )

    # 4) Ungrounded off-topic hallucination (no numbers -> pure lexical/trigram grounding test).
    off_q, off_a = _OFF_TOPIC_HALLUCINATIONS[chunk_seed % len(_OFF_TOPIC_HALLUCINATIONS)]
    noisy_items.append(
        {
            "question": f"[{chunk.chunk_id}] {off_q}",
            "answer": off_a,
            "chunk_id": chunk.chunk_id,
            "source_file": chunk.source_file,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "mock_label": "ungrounded_hallucination",
        }
    )

    # 5) Refusal / non-answer (alternating EN and KO across chunks).
    if chunk_seed % 2 == 0:
        refusal_q = f"What undisclosed external vendor SLA credit applies to {chunk.heading}?"
        refusal_a = "The provided context does not mention this detail."
    else:
        refusal_q = f"{chunk.heading}에서 외부 공급업체 보상 담당자 연락처는 무엇입니까?"
        refusal_a = "제공된 문서에는 해당 세부 사항이 제시되어 있지 않습니다."

    noisy_items.append(
        {
            "question": refusal_q,
            "answer": refusal_a,
            "chunk_id": chunk.chunk_id,
            "source_file": chunk.source_file,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "mock_label": "refusal",
        }
    )

    return noisy_items


def _call_openai_compat(
    prompt: str,
    config: ResolvedProviderConfig,
    *,
    system_prompt: str,
    timeout: float,
    max_tokens: int,
) -> str:
    """Invoke an OpenAI-compatible /chat/completions endpoint with SSRF re-validation."""
    if not config.base_url:
        raise ValueError(f"Provider preset '{config.preset}' is missing a base_url.")

    validated_base = validate_endpoint_url(
        config.base_url,
        allow_remote=config.allow_remote,
    )
    endpoint = f"{validated_base.rstrip('/')}/chat/completions"

    payload = {
        "model": config.model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(
        _SSRFGuardedRedirectHandler(allow_remote=config.allow_remote)
    )

    try:
        with opener.open(request, timeout=timeout) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(
            f"OpenAI-compatible endpoint returned HTTP {exc.code}: {err_detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Failed to reach OpenAI-compatible endpoint '{endpoint}': {exc.reason}"
        ) from exc

    decoded = json.loads(raw_body)
    choices = decoded.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        )
    return str(content)


def _call_bedrock(
    prompt: str,
    config: ResolvedProviderConfig,
    *,
    system_prompt: str,
    max_tokens: int,
) -> str:
    """Invoke optional AWS Bedrock Runtime converse API with lazy boto3 import."""
    if not config.allow_remote:
        raise SSRFValidationError(
            "Bedrock provider requires allow_remote=True (--allow-remote)."
        )
    try:
        import boto3
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'boto3' is required for preset 'bedrock'. "
            "Install it with: uv sync --extra cloud-aws"
        ) from exc

    client = boto3.client(
        service_name="bedrock-runtime",
        region_name=config.aws_region or "us-east-1",
    )
    response = client.converse(
        modelId=config.model,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"temperature": 0.0, "maxTokens": max_tokens},
    )
    blocks = response.get("output", {}).get("message", {}).get("content", [])
    return "".join(
        str(block.get("text", ""))
        for block in blocks
        if isinstance(block, dict) and "text" in block
    )


def chat_completion_text(
    prompt: str,
    config: ResolvedProviderConfig,
    *,
    system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
    timeout: float = 120.0,
    max_tokens: int = 2000,
) -> str:
    """Execute a single text completion against a validated local or cloud provider."""
    if config.kind in {"local_openai", "cloud_openai"}:
        return _call_openai_compat(
            prompt,
            config,
            system_prompt=system_prompt,
            timeout=timeout,
            max_tokens=max_tokens,
        )
    if config.kind == "cloud_bedrock":
        return _call_bedrock(
            prompt,
            config,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )
    raise ValueError(
        f"chat_completion_text does not support provider kind '{config.kind}'."
    )


def generate_qa_for_chunk(
    chunk: DocumentChunk,
    config: ResolvedProviderConfig,
    *,
    domain: str = "Technical Operations",
    num_questions: int = 4,
    language: str = "auto",
    timeout: float = 120.0,
    mock_inject_noise: bool = False,
) -> list[dict[str, Any]]:
    """Generate QA pairs for a single DocumentChunk using the configured backend."""
    if config.kind == "mock":
        return _generate_mock_qa_for_chunk(
            chunk,
            num_questions=num_questions,
            language=language,
            mock_inject_noise=mock_inject_noise,
        )

    prompt = build_qa_prompt(
        context=chunk.text,
        domain=domain,
        num_questions=num_questions,
        language=language,
    )
    raw_output = chat_completion_text(
        prompt,
        config,
        system_prompt=_DEFAULT_SYSTEM_PROMPT,
        timeout=timeout,
        max_tokens=2000,
    )
    parsed = parse_qa_json(raw_output)

    enriched: list[dict[str, Any]] = []
    for item in parsed:
        enriched.append(
            {
                "question": item["question"],
                "answer": item["answer"],
                "chunk_id": chunk.chunk_id,
                "source_file": chunk.source_file,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
            }
        )
    return enriched
