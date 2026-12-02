"""Bilingual EN/KO QA deduplication and source-grounding verification filters.

All verification and deduplication logic is strictly content-based and never
inspects synthetic evaluation metadata fields.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_OUTER_PUNCT = " \t\n\r.,;:!?\"'`()[]{}<>-–—•·"

_EN_STOPWORDS = frozenset(
    {
        "a",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "each",
        "few",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "might",
        "more",
        "most",
        "must",
        "of",
        "on",
        "or",
        "other",
        "our",
        "shall",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "these",
        "they",
        "this",
        "those",
        "to",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_KO_STOPWORDS = frozenset(
    {
        "있는",
        "하는",
        "되는",
        "대한",
        "통해",
        "위해",
        "관한",
        "따른",
        "무엇",
        "어떤",
        "어떻게",
        "경우",
        "해당",
        "관련",
    }
)

# Longest-first Korean trailing particles and polite copula/verb endings.
_KO_SUFFIXES = (
    "에서부터",
    "으로부터",
    "에서는",
    "에서도",
    "으로는",
    "으로도",
    "에게는",
    "에게도",
    "습니다",
    "입니다",
    "합니다",
    "됩니다",
    "이었다",
    "였다",
    "로서",
    "로써",
    "에서",
    "에게",
    "까지",
    "부터",
    "보다",
    "처럼",
    "만큼",
    "으로",
    "하고",
    "이며",
    "이나",
    "라도",
    "이다",
    "한다",
    "된다",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "의",
    "에",
    "로",
    "와",
    "과",
    "도",
    "만",
    "며",
    "고",
)

_EN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_KO_TOKEN_RE = re.compile(r"[가-힣]+")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![0-9A-Za-z_.])"
    r"(?:"
    r"\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?"  # IPv4 or CIDR
    r"|\d+(?:\.\d+)?[eE][+-]?\d+"  # Scientific notation (e.g. 2e-4)
    r"|\d+(?:\.\d+)?%"  # Percentage (e.g. 80%, 99.95%)
    r"|\d+(?:\.\d+)?"  # Integer or decimal
    r")"
    r"(?![0-9]|\.\d)"
)

_REFUSAL_PATTERNS = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        r"\bnot\s+mentioned\b",
        r"\bnot\s+provided\b",
        r"\bnot\s+specified\b",
        r"\bnot\s+stated\b",
        r"\bnot\s+included\b",
        r"\bnot\s+available\s+in\s+(?:the\s+)?(?:provided\s+)?(?:context|text|document|passage)\b",
        r"\b(?:cannot|can't|unable\s+to|impossible\s+to)\s+(?:be\s+)?determin(?:e|ed)\b",
        r"\bdoes\s+not\s+(?:specify|mention|state|provide|contain|include)\b",
        r"\bno\s+information\s+(?:is\s+)?(?:provided|available|given|found)\b",
        r"\binsufficient\s+information\b",
        r"\boutside\s+the\s+(?:provided\s+)?context\b",
        r"\bi\s+(?:cannot|can't|do\s+not)\s+(?:answer|find|determine)\b",
        r"제시되어\s*있지\s*않",
        r"제시되지\s*않",
        r"언급되어\s*있지\s*않",
        r"언급되지\s*않",
        r"명시되어\s*있지\s*않",
        r"기재되어\s*있지\s*않",
        r"포함되어\s*있지\s*않",
        r"나와\s*있지\s*않",
        r"알\s*수\s*없(?:습니다|다|음)",
        r"확인할\s*수\s*없",
        r"파악할\s*수\s*없",
        r"판단할\s*수\s*없",
        r"찾을\s*수\s*없",
        r"(?:관련|해당)\s*(?:정보|내용)(?:이|가)\s*없",
    )
)


@dataclass
class GroundingResult:
    """Detailed verification result for a single QA pair against its source chunk."""

    verified: bool
    grounding_score: float
    token_overlap: float
    char_ngram_support: float
    numeric_fidelity: bool
    missing_numbers: list[str]
    is_refusal: bool
    is_trivial: bool
    rejection_reasons: list[str]


@dataclass
class CurationOutcome:
    """Output of the combined source-grounding and deduplication curation pipeline."""

    verified: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    stats: dict[str, Any]


def _extract_qa_fields(item: dict[str, Any]) -> tuple[str, str]:
    """Extract (question, answer) from a QA dict supporting case-insensitive & Alpaca keys."""
    lowered = {str(k).lower(): v for k, v in item.items()}
    question = lowered.get("question") or lowered.get("instruction") or ""
    answer = lowered.get("answer") or lowered.get("output") or ""
    return str(question).strip(), str(answer).strip()


def normalize_text(text: str) -> str:
    """Normalize text via Unicode NFKC, lowercasing, whitespace collapse, and edge trim."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    collapsed = re.sub(r"\s+", " ", nfkc).strip()
    return collapsed.strip(_OUTER_PUNCT)


def _strip_korean_suffix(token: str) -> str:
    """Lightly strip a single trailing Korean particle/ending while preserving >=2 char stems."""
    for suffix in _KO_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[: -len(suffix)]
    return token


def extract_content_tokens(text: str) -> set[str]:
    """Extract bilingual EN + Korean content tokens and Hangul 2-gram shingles."""
    nfkc = unicodedata.normalize("NFKC", text or "").lower()
    tokens: set[str] = set()

    for match in _EN_TOKEN_RE.findall(nfkc):
        cleaned = match.strip("-_./")
        if len(cleaned) >= 2 and cleaned not in _EN_STOPWORDS:
            tokens.add(cleaned)

    for ko_word in _KO_TOKEN_RE.findall(nfkc):
        stem = _strip_korean_suffix(ko_word)
        if len(stem) >= 2 and stem not in _KO_STOPWORDS:
            tokens.add(stem)
        # Hangul 2-gram character shingles improve agglutinative morphology matching.
        if len(stem) >= 2:
            for idx in range(len(stem) - 1):
                shingle = stem[idx : idx + 2]
                if shingle not in _KO_STOPWORDS:
                    tokens.add(shingle)

    return tokens


def extract_numeric_tokens(text: str) -> set[str]:
    """Extract normalized numeric tokens (integers, decimals, %, IPs/CIDRs, sci-notation)."""
    nfkc = unicodedata.normalize("NFKC", text or "")
    no_commas = _THOUSANDS_COMMA_RE.sub("", nfkc)
    results: set[str] = set()
    for raw in _NUMERIC_TOKEN_RE.findall(no_commas):
        tok = raw.lower()
        results.add(tok)
    return results


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    """Generate character n-gram set from normalized text."""
    norm = normalize_text(text)
    if not norm:
        return set()
    if len(norm) < n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    """Compute Jaccard similarity between character n-gram sets of two strings."""
    ng_a = _char_ngrams(a, n=n)
    ng_b = _char_ngrams(b, n=n)
    if not ng_a or not ng_b:
        return 0.0
    return len(ng_a & ng_b) / len(ng_a | ng_b)


def _token_jaccard(a: str, b: str) -> float:
    """Compute Jaccard similarity over bilingual content token sets."""
    tok_a = extract_content_tokens(a)
    tok_b = extract_content_tokens(b)
    if not tok_a or not tok_b:
        return 0.0
    return len(tok_a & tok_b) / len(tok_a | tok_b)


def qa_similarity(qa1: dict[str, Any], qa2: dict[str, Any]) -> float:
    """Compute combined bilingual similarity between two QA pairs in [0.0, 1.0]."""
    q1, a1 = _extract_qa_fields(qa1)
    q2, a2 = _extract_qa_fields(qa2)

    norm_q1 = normalize_text(q1)
    norm_q2 = normalize_text(q2)
    if norm_q1 and norm_q1 == norm_q2:
        return 1.0

    q_char = char_ngram_jaccard(q1, q2, n=3)
    q_tok = _token_jaccard(q1, q2)
    q_seq = (
        difflib.SequenceMatcher(None, norm_q1, norm_q2).ratio()
        if (norm_q1 and norm_q2)
        else 0.0
    )
    q_sim = 0.45 * q_char + 0.35 * q_tok + 0.20 * q_seq

    if q_sim < 0.45:
        return round(q_sim, 4)

    a_char = char_ngram_jaccard(a1, a2, n=3)
    a_tok = _token_jaccard(a1, a2)
    a_sim = 0.50 * a_char + 0.50 * a_tok
    combined = 0.70 * q_sim + 0.30 * a_sim
    return round(max(q_sim, combined), 4)


def is_refusal_answer(answer: str) -> bool:
    """Detect English and Korean refusal or unanswerable placeholder answers."""
    norm = unicodedata.normalize("NFKC", answer or "").strip()
    if not norm:
        return True
    return any(pattern.search(norm) for pattern in _REFUSAL_PATTERNS)


def _parse_scalar_float(token: str) -> float | None:
    """Parse a non-IP numeric token to float for canonical equality (e.g. 4000 == 4000.0)."""
    if "/" in token or token.count(".") > 1:
        return None
    stripped = token[:-1] if token.endswith("%") else token
    try:
        return float(stripped)
    except ValueError:
        return None


def _number_is_supported(
    num_token: str,
    chunk_nums: set[str],
    chunk_scalars: set[float],
    chunk_has_percent_word: bool,
) -> bool:
    """Verify whether a numeric token from an answer is supported by the source chunk."""
    if num_token in chunk_nums:
        return True

    # Support CIDR base IP match (e.g. chunk mentions 127.0.0.0/8, answer mentions 127.0.0.0).
    if "/" not in num_token and num_token.count(".") == 3:
        for chunk_tok in chunk_nums:
            if chunk_tok.startswith(f"{num_token}/"):
                return True
        return False

    # Do not fuzzy-match IP/CIDR tokens as scalars.
    if "/" in num_token or num_token.count(".") > 1:
        return False

    # Percentage match against plain number when chunk uses "percent" / "퍼센트" / "%".
    if num_token.endswith("%"):
        base = num_token[:-1]
        if base in chunk_nums and chunk_has_percent_word:
            return True
        scalar = _parse_scalar_float(base)
        if scalar is not None and chunk_has_percent_word and scalar in chunk_scalars:
            return True
        return False

    # Match plain number against chunk percentage token (e.g. chunk "80%" vs answer "80 percent").
    if f"{num_token}%" in chunk_nums:
        return True

    scalar = _parse_scalar_float(num_token)
    if scalar is not None and scalar in chunk_scalars:
        return True

    return False


def verify_grounding(
    qa: dict[str, Any],
    chunk_text: str,
    *,
    min_grounding: float = 0.45,
) -> GroundingResult:
    """Verify lexical grounding, numeric fidelity, non-refusal, and non-triviality."""
    question, answer = _extract_qa_fields(qa)
    norm_q = normalize_text(question)
    norm_a = normalize_text(answer)
    chunk_norm = normalize_text(chunk_text)

    rejection_reasons: list[str] = []

    if not chunk_norm:
        return GroundingResult(
            verified=False,
            grounding_score=0.0,
            token_overlap=0.0,
            char_ngram_support=0.0,
            numeric_fidelity=False,
            missing_numbers=[],
            is_refusal=is_refusal_answer(answer),
            is_trivial=len(norm_a) < 12,
            rejection_reasons=["missing_source_chunk"],
        )

    refusal = is_refusal_answer(answer)
    if refusal:
        rejection_reasons.append("refusal_or_non_answer")

    trivial = len(norm_a) < 12 or len(norm_q) < 5 or norm_a == norm_q
    if trivial:
        rejection_reasons.append("trivial_or_echo_answer")

    ans_tokens = extract_content_tokens(answer)
    chunk_tokens = extract_content_tokens(chunk_text)
    if ans_tokens:
        supported_tokens = sum(
            1
            for tok in ans_tokens
            if tok in chunk_tokens or (len(tok) >= 3 and tok in chunk_norm)
        )
        token_overlap = supported_tokens / len(ans_tokens)
    else:
        token_overlap = 0.0

    ans_ngrams = _char_ngrams(answer, n=3)
    chunk_ngrams = _char_ngrams(chunk_text, n=3)
    if ans_ngrams:
        char_ngram_support = len(ans_ngrams & chunk_ngrams) / len(ans_ngrams)
    else:
        char_ngram_support = 0.0

    grounding_score = round(
        max(0.0, min(1.0, 0.65 * token_overlap + 0.35 * char_ngram_support)),
        4,
    )

    ans_nums = extract_numeric_tokens(answer)
    chunk_nums = extract_numeric_tokens(chunk_text)
    chunk_scalars = {
        val
        for tok in chunk_nums
        if (val := _parse_scalar_float(tok)) is not None
    }
    chunk_has_percent_word = any(
        marker in chunk_norm for marker in ("%", "percent", "퍼센트", "프로")
    )

    missing_numbers = sorted(
        num
        for num in ans_nums
        if not _number_is_supported(num, chunk_nums, chunk_scalars, chunk_has_percent_word)
    )
    numeric_fidelity = len(missing_numbers) == 0
    for missing in missing_numbers:
        rejection_reasons.append(f"ungrounded_number:{missing}")

    if grounding_score < min_grounding:
        rejection_reasons.append("low_grounding_score")

    return GroundingResult(
        verified=len(rejection_reasons) == 0,
        grounding_score=grounding_score,
        token_overlap=round(token_overlap, 4),
        char_ngram_support=round(char_ngram_support, 4),
        numeric_fidelity=numeric_fidelity,
        missing_numbers=missing_numbers,
        is_refusal=refusal,
        is_trivial=trivial,
        rejection_reasons=rejection_reasons,
    )


def _count_raw_duplicates(
    items: Sequence[dict[str, Any]],
    *,
    dedup_threshold: float,
) -> int:
    """Count exact and near duplicates across the full raw input stream."""
    kept: list[dict[str, Any]] = []
    dup_count = 0
    for item in items:
        q_norm = normalize_text(_extract_qa_fields(item)[0])
        is_dup = False
        for existing in kept:
            ex_q_norm = normalize_text(_extract_qa_fields(existing)[0])
            if q_norm and q_norm == ex_q_norm:
                is_dup = True
                break
            if qa_similarity(item, existing) >= dedup_threshold:
                is_dup = True
                break
        if is_dup:
            dup_count += 1
        else:
            kept.append(item)
    return dup_count


def curate_qa_pairs(
    qa_pairs: Sequence[dict[str, Any]],
    chunks_by_id: dict[str, str],
    *,
    dedup_threshold: float = 0.78,
    min_grounding: float = 0.45,
) -> CurationOutcome:
    """Run source-grounding verification followed by exact + near-duplicate deduplication."""
    total_input = len(qa_pairs)
    if total_input == 0:
        return CurationOutcome(
            verified=[],
            rejected=[],
            stats={
                "total_input": 0,
                "verified_count": 0,
                "rejected_count": 0,
                "exact_duplicates_removed": 0,
                "near_duplicates_removed": 0,
                "ungrounded_removed": 0,
                "numeric_hallucinations_removed": 0,
                "refusals_removed": 0,
                "trivial_removed": 0,
                "mean_grounding_raw": 0.0,
                "mean_grounding_verified": 0.0,
                "duplicate_rate_raw": 0.0,
                "duplicate_rate_verified": 0.0,
                "grounding_pass_rate_raw": 0.0,
                "grounding_pass_rate_verified": 0.0,
                "numeric_fidelity_rate_raw": 0.0,
                "numeric_fidelity_rate_verified": 0.0,
                "refusal_rate_raw": 0.0,
                "refusal_rate_verified": 0.0,
            },
        )

    raw_duplicate_count = _count_raw_duplicates(qa_pairs, dedup_threshold=dedup_threshold)

    candidates: list[tuple[int, dict[str, Any], GroundingResult]] = []
    rejected: list[dict[str, Any]] = []

    raw_grounding_scores: list[float] = []
    raw_grounding_passed = 0
    raw_numeric_passed = 0
    raw_refusals = 0

    refusals_removed = 0
    numeric_hallucinations_removed = 0
    trivial_removed = 0
    ungrounded_removed = 0

    for orig_idx, raw_item in enumerate(qa_pairs):
        question, answer = _extract_qa_fields(raw_item)
        requested_cid = str(raw_item.get("chunk_id") or "")

        if requested_cid and requested_cid in chunks_by_id:
            matched_cid = requested_cid
            chunk_text = chunks_by_id[requested_cid]
            result = verify_grounding(raw_item, chunk_text, min_grounding=min_grounding)
        elif chunks_by_id:
            best_cid = ""
            best_res: GroundingResult | None = None
            for cid, text in chunks_by_id.items():
                res = verify_grounding(raw_item, text, min_grounding=min_grounding)
                if best_res is None or (
                    (res.verified, res.grounding_score)
                    > (best_res.verified, best_res.grounding_score)
                ):
                    best_cid = cid
                    best_res = res
            assert best_res is not None
            matched_cid = best_cid
            result = best_res
        else:
            matched_cid = ""
            result = verify_grounding(raw_item, "", min_grounding=min_grounding)

        raw_grounding_scores.append(result.grounding_score)
        if result.verified:
            raw_grounding_passed += 1
        if result.numeric_fidelity:
            raw_numeric_passed += 1
        if result.is_refusal:
            raw_refusals += 1

        record = dict(raw_item)
        record["question"] = question
        record["answer"] = answer
        record["matched_chunk_id"] = matched_cid
        if not record.get("chunk_id") and matched_cid:
            record["chunk_id"] = matched_cid
        record["grounding_score"] = result.grounding_score
        record["numeric_fidelity"] = result.numeric_fidelity
        record["verified"] = result.verified
        record["rejection_reasons"] = list(result.rejection_reasons)

        if result.verified:
            candidates.append((orig_idx, record, result))
        else:
            rejected.append(record)
            if result.is_refusal:
                refusals_removed += 1
            elif not result.numeric_fidelity:
                numeric_hallucinations_removed += 1
            elif result.is_trivial:
                trivial_removed += 1
            else:
                ungrounded_removed += 1

    # Deduplicate verified candidates, keeping the highest-grounded copy on collision.
    candidates.sort(key=lambda entry: (-entry[2].grounding_score, entry[0]))

    kept_entries: list[tuple[int, dict[str, Any], GroundingResult]] = []
    exact_duplicates_removed = 0
    near_duplicates_removed = 0

    for orig_idx, cand, res in candidates:
        cand_q_norm = normalize_text(cand["question"])
        dup_reason: str | None = None
        for _, existing, _ in kept_entries:
            ex_q_norm = normalize_text(existing["question"])
            if cand_q_norm and cand_q_norm == ex_q_norm:
                dup_reason = "exact_duplicate"
                break
            if qa_similarity(cand, existing) >= dedup_threshold:
                dup_reason = "near_duplicate"
                break

        if dup_reason is not None:
            cand["verified"] = False
            cand["rejection_reasons"] = [*cand["rejection_reasons"], dup_reason]
            rejected.append(cand)
            if dup_reason == "exact_duplicate":
                exact_duplicates_removed += 1
            else:
                near_duplicates_removed += 1
        else:
            kept_entries.append((orig_idx, cand, res))

    # Restore natural document order among verified records.
    kept_entries.sort(key=lambda entry: entry[0])
    verified = [entry[1] for entry in kept_entries]
    verified_count = len(verified)

    mean_grounding_raw = round(sum(raw_grounding_scores) / total_input, 4)
    mean_grounding_verified = (
        round(sum(entry[2].grounding_score for entry in kept_entries) / verified_count, 4)
        if verified_count > 0
        else 0.0
    )

    stats: dict[str, Any] = {
        "total_input": total_input,
        "verified_count": verified_count,
        "rejected_count": len(rejected),
        "exact_duplicates_removed": exact_duplicates_removed,
        "near_duplicates_removed": near_duplicates_removed,
        "ungrounded_removed": ungrounded_removed,
        "numeric_hallucinations_removed": numeric_hallucinations_removed,
        "refusals_removed": refusals_removed,
        "trivial_removed": trivial_removed,
        "mean_grounding_raw": mean_grounding_raw,
        "mean_grounding_verified": mean_grounding_verified,
        "duplicate_rate_raw": round(raw_duplicate_count / total_input, 4),
        "duplicate_rate_verified": 0.0,
        "grounding_pass_rate_raw": round(raw_grounding_passed / total_input, 4),
        "grounding_pass_rate_verified": 1.0 if verified_count > 0 else 0.0,
        "numeric_fidelity_rate_raw": round(raw_numeric_passed / total_input, 4),
        "numeric_fidelity_rate_verified": 1.0 if verified_count > 0 else 0.0,
        "refusal_rate_raw": round(raw_refusals / total_input, 4),
        "refusal_rate_verified": 0.0,
    }

    return CurationOutcome(verified=verified, rejected=rejected, stats=stats)
