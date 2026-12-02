# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability (for example, an SSRF guard bypass, credential exposure, or unsafe PDF/JSON handling), please do **not** open a public GitHub issue with exploit details.

Instead, report it privately via GitHub Security Advisories on this repository (`Security` → `Advisories` → `Report a vulnerability`). Please include:
- A concise description of the issue and affected module.
- Minimal reproduction steps or test input.
- Suggested remediation if known.

## Security Model & Built-in Guardrails

`PDFtoQA-LLM-Trainer` is designed for processing sensitive internal PDFs in air-gapped or local-first environments:

1. **Strict Loopback SSRF Guard (`src/pdftoqa/presets.py`)**:
   - Local presets (`ollama`, `mlx`, `vllm`) only permit `http`/`https` URLs pointing to loopback hosts (`127.0.0.1`, `::1`, or `localhost` resolving exclusively to loopback addresses).
   - Embedded credentials (`user:pass@host`) and non-HTTP schemes (`file://`, `gopher://`, etc.) are always rejected.
   - Cloud metadata and link-local ranges (`169.254.0.0/16`, `fe80::/10`, `0.0.0.0`, `::`, `metadata.google.internal`) are blocked unconditionally — even when `--allow-remote` is explicitly passed for remote OpenAI-compatible endpoints.
   - Every HTTP request re-validates the resolved endpoint before transmission.

2. **Opt-In Cloud Adapters Only**:
   - External cloud calls (`bedrock`, `openai-compat`) are disabled by default and require explicit `--allow-remote` consent.
   - Offline `--mock` mode makes zero network calls and requires zero API keys.

3. **Repository Hygiene Gate (`scripts/audit_repo_hygiene.py`)**:
   - CI runs `make audit-hygiene` on every push and pull request to block committed credentials, AWS account IDs in URIs/ARNs, personal workstation paths, unredacted emails, notebook outputs/widgets, and forbidden media artifacts.

## Handling Sensitive Documents

- Never commit internal, customer, or third-party copyrighted PDFs, extracted figures, or generated QA pairs into Git.
- Always scrub PII from source documents before generating fine-tuning datasets; language models memorize rare facts present in LoRA training sets.
