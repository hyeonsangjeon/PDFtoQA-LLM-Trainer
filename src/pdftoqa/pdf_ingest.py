"""Deterministic PDF ingestion and chunking (pypdf default, optional unstructured)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_HEADING_PATTERN = re.compile(
    r"^(?:section\s+\d+|chapter\s+\d+|appendix\s+[a-z0-9]+|\d+(?:\.\d+)*[.):]\s+\S|#{1,4}\s+\S)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+")


@dataclass
class DocumentChunk:
    """A single normalized, content-hashed text chunk extracted from a PDF."""

    chunk_id: str
    source_file: str
    page_start: int
    page_end: int
    heading: str
    text: str
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Convert chunk to a JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentChunk:
        """Reconstruct a DocumentChunk from a dictionary."""
        text = str(data["text"])
        sha256 = str(data.get("sha256") or compute_sha256(text))
        return cls(
            chunk_id=str(data["chunk_id"]),
            source_file=str(data.get("source_file", "")),
            page_start=int(data.get("page_start", 1)),
            page_end=int(data.get("page_end", data.get("page_start", 1))),
            heading=str(data.get("heading", "")),
            text=text,
            sha256=sha256,
        )


def compute_sha256(text: str) -> str:
    """Compute a deterministic UTF-8 SHA-256 hex digest for chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_page_text(raw_text: str) -> str:
    """Normalize PDF page whitespace while preserving paragraph boundaries."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                paragraphs.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append("\n".join(current))

    return "\n\n".join(paragraphs).strip()


def _detect_heading(text: str, page_num: int) -> str:
    """Detect a concise heading from the top lines of a page or chunk."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:5]:
        if _HEADING_PATTERN.match(line) and len(line) <= 120:
            return line
    if lines:
        first = lines[0]
        if len(first) <= 90 and not first.endswith("."):
            return first
        return first[:80].rstrip() + ("..." if len(first) > 80 else "")
    return f"Page {page_num}"


def _split_long_unit(unit: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split an oversized paragraph deterministically along sentence or word boundaries."""
    if len(unit) <= max_chars:
        return [unit]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
    if len(sentences) <= 1:
        # Hard word-boundary fallback when a single sentence exceeds max_chars.
        pieces: list[str] = []
        start = 0
        while start < len(unit):
            end = min(len(unit), start + max_chars)
            if end < len(unit):
                ws = unit.rfind(" ", start + max_chars // 2, end)
                if ws > start:
                    end = ws
            piece = unit[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= len(unit):
                break
            start = max(start + 1, end - overlap_chars)
        return pieces

    pieces = []
    buf = ""
    for sent in sentences:
        if not buf:
            if len(sent) > max_chars:
                pieces.extend(_split_long_unit(sent, max_chars, overlap_chars))
            else:
                buf = sent
        elif len(buf) + 1 + len(sent) <= max_chars:
            buf = f"{buf} {sent}"
        else:
            pieces.append(buf)
            tail = buf[-overlap_chars:].strip() if overlap_chars > 0 else ""
            if tail and len(tail) + 1 + len(sent) <= max_chars:
                buf = f"{tail} {sent}"
            elif len(sent) > max_chars:
                pieces.extend(_split_long_unit(sent, max_chars, overlap_chars))
                buf = ""
            else:
                buf = sent
    if buf:
        pieces.append(buf)
    return pieces


def _split_page_text(
    text: str,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    """Split normalized page text along paragraph and sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            units.extend(_split_long_unit(para, max_chars, overlap_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= max_chars:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            tail = current[-overlap_chars:].strip() if overlap_chars > 0 else ""
            if tail and len(tail) + 2 + len(unit) <= max_chars:
                current = f"{tail}\n\n{unit}"
            else:
                current = unit
    if current:
        chunks.append(current)

    return chunks


def _extract_with_pypdf(
    pdf_file: Path,
    *,
    max_chars: int,
    overlap_chars: int,
    min_chars: int,
) -> list[DocumentChunk]:
    """Extract chunks using pypdf (pure-Python, lightweight, CPU-only)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "Core dependency 'pypdf' is required for PDF extraction. "
            "Install dependencies with: uv sync"
        ) from exc

    reader = PdfReader(str(pdf_file))
    source_name = pdf_file.name
    raw_segments: list[tuple[int, str, str]] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        normalized = _normalize_page_text(extracted)
        if not normalized:
            continue

        page_heading = _detect_heading(normalized, page_idx)
        pieces = _split_page_text(
            normalized,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        for piece in pieces:
            heading = _detect_heading(piece, page_idx)
            if heading.startswith("Page ") and page_heading:
                heading = page_heading
            raw_segments.append((page_idx, heading, piece))

    filtered = [seg for seg in raw_segments if len(seg[2]) >= min_chars]
    selected = filtered if filtered else raw_segments

    chunks: list[DocumentChunk] = []
    for idx, (page_num, heading, text) in enumerate(selected, start=1):
        chunks.append(
            DocumentChunk(
                chunk_id=f"chunk-{idx:04d}",
                source_file=source_name,
                page_start=page_num,
                page_end=page_num,
                heading=heading,
                text=text,
                sha256=compute_sha256(text),
            )
        )
    return chunks


def _extract_with_unstructured(
    pdf_file: Path,
    *,
    max_chars: int,
    overlap_chars: int,
    min_chars: int,
) -> list[DocumentChunk]:
    """Extract chunks using optional unstructured.partition.pdf."""
    try:
        from unstructured.partition.pdf import partition_pdf
    except ImportError as exc:
        raise ImportError(
            "Optional parser 'unstructured' is not installed. "
            "Install it with: uv sync --extra unstructured"
        ) from exc

    elements = partition_pdf(
        filename=str(pdf_file),
        chunking_strategy="by_title",
        max_characters=max_chars,
        new_after_n_chars=max(min_chars, max_chars - overlap_chars),
        combine_text_under_n_chars=min(max(min_chars * 2, 1), max_chars // 2),
    )

    source_name = pdf_file.name
    chunks: list[DocumentChunk] = []
    idx = 0
    for element in elements:
        raw_text = getattr(element, "text", None) or ""
        normalized = _normalize_page_text(raw_text)
        if not normalized or len(normalized) < min_chars:
            continue
        meta = getattr(element, "metadata", None)
        page_num = int(getattr(meta, "page_number", None) or 1)
        idx += 1
        chunks.append(
            DocumentChunk(
                chunk_id=f"chunk-{idx:04d}",
                source_file=source_name,
                page_start=page_num,
                page_end=page_num,
                heading=_detect_heading(normalized, page_num),
                text=normalized,
                sha256=compute_sha256(normalized),
            )
        )
    return chunks


def extract_chunks_from_pdf(
    pdf_path: Path | str,
    *,
    parser: str = "pypdf",
    max_chars: int = 1800,
    overlap_chars: int = 200,
    min_chars: int = 80,
) -> list[DocumentChunk]:
    """Extract deterministic DocumentChunk records from a PDF file."""
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")
    if min_chars < 0:
        raise ValueError("min_chars must be non-negative.")

    parser_key = parser.strip().lower()
    if parser_key == "pypdf":
        return _extract_with_pypdf(
            pdf_file,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            min_chars=min_chars,
        )
    if parser_key == "unstructured":
        return _extract_with_unstructured(
            pdf_file,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            min_chars=min_chars,
        )
    raise ValueError(
        f"Unsupported PDF parser '{parser}'. Choose 'pypdf' or 'unstructured'."
    )


def save_chunks(chunks: Sequence[DocumentChunk], path: Path | str) -> Path:
    """Persist DocumentChunk records as UTF-8 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.to_dict() for chunk in chunks]
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_chunks(path: Path | str) -> list[DocumentChunk]:
    """Load DocumentChunk records from a UTF-8 JSON file."""
    in_path = Path(path)
    raw = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array of chunks in {in_path}")
    return [DocumentChunk.from_dict(item) for item in raw if isinstance(item, dict)]
