"""Generate a deterministic, MIT-licensed 4-page synthetic technical handbook PDF.

The generated handbook serves as a clean, zero-PII, zero-third-party-copyright input
fixture for air-gapped PDF-to-QA extraction, deduplication, grounding verification,
and LoRA dataset preparation demos and tests.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer

DOCUMENT_TITLE = "AirGapOps Enterprise LLM Governance & Operations Handbook (Synthetic Sample v1.0)"
DOCUMENT_AUTHOR = "PDFtoQA-LLM-Trainer Contributors"
DOCUMENT_SUBJECT = (
    "Synthetic air-gapped enterprise LLM governance, document ingestion, "
    "QA curation, and LoRA fine-tuning handoff handbook"
)


@dataclass(frozen=True)
class HandbookSection:
    """One self-contained page section of the synthetic handbook."""

    heading: str
    subtitle: str
    paragraphs: tuple[str, ...]
    bullets: tuple[str, ...]


SECTIONS: tuple[HandbookSection, ...] = (
    HandbookSection(
        heading="Section 1: Air-Gapped Network Isolation & Loopback Policy",
        subtitle="Strict localhost binding, port allocation, SSRF blocking, and zero telemetry.",
        paragraphs=(
            (
                "Enterprise air-gapped LLM pipelines must execute entirely inside isolated "
                "compute boundaries with outbound internet disabled across document ingestion, "
                "QA generation, and fine-tuning stages. Model weights, tokenizers, and Python "
                "dependencies are staged from verified internal mirrors before pipeline startup."
            ),
            (
                "All local inference endpoints must bind exclusively to the IPv4 loopback address "
                "127.0.0.1 rather than wildcard interfaces such as 0.0.0.0. Standardized loopback "
                "ports prevent runtime collisions across workstations and build servers: Ollama "
                "listens on port 11434, Apple Silicon MLX servers listen on port 8080, and vLLM "
                "OpenAI-compatible servers listen on port 8000."
            ),
            (
                "To neutralize server-side request forgery against cloud instance metadata "
                "endpoints, the link-local cloud metadata CIDR 169.254.0.0/16 is blocked at both "
                "the application HTTP client layer and the host firewall layer. Zero external "
                "telemetry is permitted: usage beacons, remote crash uploads, and external "
                "prompt logging remain permanently disabled."
            ),
        ),
        bullets=(
            "Loopback binding: local inference endpoints bind to 127.0.0.1 only.",
            "Standard runtime ports: Ollama port 11434, Apple Silicon MLX port 8080, "
            "and vLLM port 8000.",
            "Network egress: outbound internet disabled during extraction, curation, and training.",
            "Metadata protection: cloud metadata CIDR 169.254.0.0/16 blocked at client and "
            "firewall layers.",
            "Observability discipline: zero external telemetry; audit trails stay strictly local.",
        ),
    ),
    HandbookSection(
        heading="Section 2: Document Ingestion & Chunking Standards",
        subtitle="Deterministic section-aware chunking, PII scrubbing, and SHA-256 provenance.",
        paragraphs=(
            (
                "PDF extraction uses deterministic section-aware chunking so technical manuals, "
                "runbooks, and architecture specifications split cleanly along heading and "
                "paragraph boundaries. Deterministic splitting guarantees reproducible chunk "
                "identifiers across repeated executions on identical source documents."
            ),
            (
                "Each text chunk must obey strict length boundaries: maximum 1800 characters per "
                "chunk, 200 character overlap between consecutive chunks inside the same section "
                "to preserve cross-paragraph context, and minimum 120 characters per chunk so "
                "fragmented headers, page footers, or isolated labels are filtered or merged."
            ),
            (
                "Sensitive customer PII, including personal names, email addresses, telephone "
                "numbers, internal filesystem paths, and account identifiers, must be scrubbed "
                "before ingestion. Every surviving chunk records a deterministic SHA-256 content "
                "hash alongside its source filename, section header, and page number for "
                "end-to-end audit traceability."
            ),
        ),
        bullets=(
            "Chunking strategy: deterministic section-aware chunking with UTF-8 normalization.",
            "Maximum chunk length: 1800 characters per chunk.",
            "Context preservation: 200 character overlap across adjacent chunks.",
            "Minimum chunk length: 120 characters per chunk to discard noisy fragments.",
            "Privacy and provenance: sensitive customer PII scrubbed before ingestion, and "
            "SHA-256 content hashes recorded per chunk for traceability.",
        ),
    ),
    HandbookSection(
        heading="Section 3: QA Curation, Deduplication & Grounding Thresholds",
        subtitle=(
            "Two-stage deduplication, lexical grounding, numeric fidelity, and anti-overfitting."
        ),
        paragraphs=(
            (
                "Raw synthetic QA pairs generated from technical documents frequently include "
                "repetitive paraphrases, unverified extrapolations, or canned refusal replies. "
                "Every candidate pair must clear automated deduplication and source-grounding "
                "verification gates before entering a training split."
            ),
            (
                "Deduplication combines exact normalized deduplication over whitespace- and "
                "case-folded text with near-duplicate filtering at a similarity threshold of 0.78. "
                "Source grounding enforces a minimum lexical grounding score of 0.45 against the "
                "originating chunk so answers retain verifiable domain terminology."
            ),
            (
                "Numeric verification requires 100% numeric token fidelity between each answer and "
                "its source chunk; any invented port number, percentage, or parameter threshold "
                "triggers immediate rejection. Refusal phrases are rejected automatically, and "
                "extraction enforces a maximum of 5 QA pairs per chunk to prevent overfitting "
                "to lengthy sections."
            ),
        ),
        bullets=(
            "Deduplication: exact normalized deduplication plus near-duplicate similarity "
            "threshold 0.78.",
            "Lexical grounding: minimum lexical grounding score 0.45 against the source chunk.",
            (
                "Numeric accuracy: 100% numeric token fidelity required between answer and "
                "source chunk."
            ),
            "Refusal filtering: refusal phrases rejected automatically during verification.",
            "Per-chunk cap: maximum 5 QA pairs per chunk to prevent overfitting.",
        ),
    ),
    HandbookSection(
        heading="Section 4: LoRA Fine-Tuning & Quantized Serving Handoff",
        subtitle=(
            "Starter QLoRA hyperparameters, leak-free splits, JSONL schemas, and serving handoff."
        ),
        paragraphs=(
            (
                "Curated QA pairs that pass verification are packaged into reproducible "
                "instruction datasets tailored for parameter-efficient fine-tuning on single-GPU "
                "workstations or Apple Silicon machines. The recommended starter QLoRA config "
                "uses LoRA rank r=16, lora_alpha=32, lora_dropout=0.05, learning rate 2e-4, and "
                "max sequence length 4096."
            ),
            (
                "Dataset partitioning applies an 80% train and 20% held-out eval split grouped "
                "by source chunk so related questions derived from the same passage never leak "
                "between training and evaluation folds. Grouping by source chunk ensures held-out "
                "metrics measure genuine domain generalization rather than memorization."
            ),
            (
                "Verified JSONL datasets are exported in both Alpaca and ChatML messages schemas "
                "for direct consumption by Unsloth or MLX training workflows. Trained adapters "
                "and merged checkpoints hand off cleanly to downstream INT4 quantization and vLLM "
                "serving pipelines in tune-shrink-serve."
            ),
        ),
        bullets=(
            "Recommended starter QLoRA config: LoRA rank r=16, lora_alpha=32, lora_dropout=0.05, "
            "learning rate 2e-4, max sequence length 4096.",
            "Leak-free split: 80% train / 20% held-out eval grouped by source chunk.",
            "Export schemas: verified JSONL exported in Alpaca and ChatML messages schemas.",
            "Training runtimes: compatible with Unsloth and Apple Silicon MLX workflows.",
            "Serving handoff: downstream INT4 quantization and vLLM serving in tune-shrink-serve.",
        ),
    ),
)


def build_sample_pdf(output_path: Path) -> Path:
    """Render the deterministic 4-page synthetic handbook PDF to ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Enable ReportLab invariant mode for deterministic PDF metadata and trailer IDs.
    rl_config.invariant = 1

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.85 * inch,
        rightMargin=0.85 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.85 * inch,
        title=DOCUMENT_TITLE,
        author=DOCUMENT_AUTHOR,
        subject=DOCUMENT_SUBJECT,
        invariant=1,
    )

    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "HandbookTitle",
        parent=base["Title"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=22,
        textColor=colors.HexColor("#111827"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "HandbookMeta",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=base["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=4,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SectionSubtitle",
        parent=base["Italic"],
        fontName="Helvetica-Oblique",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#374151"),
        spaceAfter=10,
    )
    body_style = ParagraphStyle(
        "HandbookBody",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15.5,
        textColor=colors.HexColor("#111827"),
        spaceAfter=10,
    )
    bullet_heading_style = ParagraphStyle(
        "BulletHeading",
        parent=base["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#111827"),
        spaceBefore=6,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "HandbookBullet",
        parent=body_style,
        leftIndent=16,
        firstLineIndent=-10,
        spaceAfter=6,
    )

    story: list[object] = []

    for index, section in enumerate(SECTIONS):
        if index == 0:
            story.append(Paragraph(DOCUMENT_TITLE, title_style))
            story.append(
                Paragraph(
                    f"Author: {DOCUMENT_AUTHOR} | License: MIT | Synthetic Technical Fixture",
                    meta_style,
                )
            )
            story.append(
                HRFlowable(
                    width="100%",
                    thickness=1,
                    color=colors.HexColor("#CBD5E1"),
                    spaceBefore=2,
                    spaceAfter=14,
                )
            )

        story.append(Paragraph(section.heading, heading_style))
        story.append(Paragraph(section.subtitle, subtitle_style))

        for para in section.paragraphs:
            story.append(Paragraph(para, body_style))

        story.append(Spacer(1, 4))
        story.append(Paragraph("Key Operational Specifications", bullet_heading_style))
        for item in section.bullets:
            story.append(Paragraph(f"- {item}", bullet_style))

        if index < len(SECTIONS) - 1:
            story.append(PageBreak())

    doc.build(story)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate the deterministic 4-page synthetic AirGapOps sample handbook PDF."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/sample_airgap_handbook.pdf"),
        help=(
            "Destination path for the generated PDF "
            "(default: examples/sample_airgap_handbook.pdf)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    written = build_sample_pdf(args.output)
    print(f"Generated deterministic synthetic sample PDF: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
