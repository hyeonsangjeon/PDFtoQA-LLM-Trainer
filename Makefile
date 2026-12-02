PYTHON ?= 3.12

.PHONY: install sample-pdf demo eval test lint audit-hygiene clean

install:
	uv sync --python $(PYTHON) --extra dev --extra eval

sample-pdf:
	uv run --python $(PYTHON) python scripts/generate_sample_pdf.py --output examples/sample_airgap_handbook.pdf

demo:
	uv run --python $(PYTHON) pdftoqa demo --pdf examples/sample_airgap_handbook.pdf --output-dir examples

eval:
	uv run --python $(PYTHON) pdftoqa eval --pdf examples/sample_airgap_handbook.pdf --output-dir eval/results --chart-out assets/images/eval_before_after.png --mode offline

test:
	uv run --python $(PYTHON) pytest -q

lint:
	uv run --python $(PYTHON) ruff check src tests scripts pdf_qa_extraction

audit-hygiene:
	uv run --python $(PYTHON) python scripts/audit_repo_hygiene.py

clean:
	rm -rf .pytest_cache .ruff_cache eval/tmp
	find . -type d -name "__pycache__" -not -path "./.venv/*" -prune -exec rm -rf {} +
