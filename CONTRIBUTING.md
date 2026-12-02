# Contributing to PDFtoQA-LLM-Trainer

Thank you for helping improve `PDFtoQA-LLM-Trainer`. This project prioritizes air-gapped local safety, deterministic dataset curation, and clean OSS hygiene.

## Local Development Setup

Install [uv](https://docs.astral.sh/uv/) and pin Python 3.12 (supported range: `>=3.11,<3.13`):

```bash
make install
make test
make lint
make eval
make audit-hygiene
```

## Pull Request Checklist

Before opening a pull request, confirm every check passes locally:

1. **Tests & Lint**: `make test` and `make lint` pass with zero errors.
2. **Reproducible Evaluation**: If you modify chunking, filtering, or evaluation logic, re-run `make eval` and verify `eval/results/offline_eval_summary.json` and `assets/images/eval_before_after.png` stay consistent. Never fabricate or extrapolate live GPU LoRA numbers.
3. **Security & Hygiene Gate**: `make audit-hygiene` passes cleanly:
   - No API keys, AWS credentials, or 12-digit AWS account IDs in URIs/ARNs.
   - No personal workstation paths, raw personal emails, or proprietary/third-party PDFs.
   - All `.ipynb` notebooks have cleared `outputs`, `execution_count: null`, and no `metadata.widgets`.
   - No `.mp4` files committed; any updated demo GIF obeys `<= 720px`, `<= 60` frames, `<= 2 MB`.
4. **Loopback Safety**: Changes to provider/client networking must preserve the strict loopback SSRF guard (`validate_endpoint_url`) for local presets (`ollama`, `mlx`, `vllm`) and unconditional link-local/cloud-metadata blocking.

## Scope Guidelines

- Keep core dependencies lightweight and CPU-friendly (`pypdf` + Python stdlib).
- Gate heavy OCR or cloud SDK integrations behind optional extras (`[unstructured]`, `[cloud-aws]`) with lazy imports.
- Add focused unit tests in `tests/` for any new filter rule, preset, or parser edge case.
