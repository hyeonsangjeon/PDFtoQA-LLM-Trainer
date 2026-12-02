# CPU-first, non-root container image for the local-first pdftoqa CLI.
#
# Build from the repository root:
#   docker build -f pdf_qa_extraction/Dockerfile -t pdftoqa-local .
#
# Optional extras (e.g., unstructured OCR or AWS Bedrock/SageMaker adapter):
#   docker build -f pdf_qa_extraction/Dockerfile --build-arg EXTRA=unstructured -t pdftoqa-ocr .
#   docker build -f pdf_qa_extraction/Dockerfile --build-arg EXTRA=cloud-aws -t pdftoqa-aws .
FROM python:3.12-slim

ARG EXTRA=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system appuser && \
    useradd --system --gid appuser --create-home appuser

COPY pyproject.toml README.md* ./
COPY src/ ./src/
COPY examples/ ./examples/
COPY pdf_qa_extraction/ ./pdf_qa_extraction/

RUN if [ -n "${EXTRA}" ]; then \
        python -m pip install --no-cache-dir ".[${EXTRA}]"; \
    else \
        python -m pip install --no-cache-dir .; \
    fi && \
    chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["pdftoqa"]
CMD ["--help"]
