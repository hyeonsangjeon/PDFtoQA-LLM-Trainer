#!/usr/bin/env python3
"""Repository hygiene auditor for PDFtoQA-LLM-Trainer.

Checks the working tree for accidental leaks and repository bloat:
1. Secrets & credentials (AWS keys, HF/OpenAI/GitHub tokens, PEM private keys)
2. 12-digit AWS account IDs in S3, ECR, or ARN strings
3. Personal filesystem paths, internal hostnames, and legacy personal handles
4. Unredacted email addresses (outside explicit placeholder/noreply allowlist)
5. Forbidden legacy files and video artifacts
6. Jupyter notebook cleanliness (empty outputs, null execution_count, no widgets)
7. Demo GIF size, width, and frame-count budgets when assets/images/demo.gif exists

Exits 0 when clean, 1 when one or more findings are detected.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
    }
)

EXCLUDED_FILES: frozenset[str] = frozenset({".git", "uv.lock"})

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".tiff",
        ".pdf",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".whl",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
    }
)

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        "fsi_data.pdf",
        "figure-2-1.jpg",
        "figure-3-2.jpg",
        ".env_bak",
        ".env",
        "HyperParameterInspect.ipynb",
    }
)

ALLOWLISTED_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "example.com",
        "example.org",
        "users.noreply.github.com",
        "github.com",
    }
)

PLACEHOLDER_SECRET_MARKERS: tuple[str, ...] = (
    "<",
    ">",
    "your_",
    "your-",
    "replace",
    "changeme",
    "placeholder",
    "example",
    "dummy",
    "fake",
    "test",
    "xxxx",
    "****",
    "os.environ",
    "os.getenv",
    "${",
    "$aws",
)

GIF_MAX_BYTES = 2 * 1024 * 1024
GIF_MAX_WIDTH = 720
GIF_MAX_FRAMES = 60

# Encoded legacy handle fingerprints so this script contains zero personal handles verbatim.
_LEGACY_HANDLE_HEX: tuple[str, ...] = (
    "6c6c6d2d68736a656f6e",
    "6d6f64656e6166333630",
    "77696e676e757430333130",
)


@dataclass(frozen=True)
class Finding:
    category: str
    path: str
    line: int | None
    detail: str


def _build_legacy_handle_regex() -> re.Pattern[str]:
    tokens = [re.escape(bytes.fromhex(h).decode("ascii")) for h in _LEGACY_HANDLE_HEX]
    return re.compile(r"\b(?:" + "|".join(tokens) + r")\b", re.IGNORECASE)


def _redact(value: str) -> str:
    cleaned = value.strip()
    length = len(cleaned)
    if length <= 8:
        return f"[REDACTED len={length}]"
    return f"{cleaned[:3]}...[REDACTED len={length}]...{cleaned[-2:]}"


def _is_placeholder_secret(value: str) -> bool:
    stripped = value.strip().strip("\"'")
    if len(stripped) < 16:
        return True
    lower = stripped.lower()
    if any(marker in lower for marker in PLACEHOLDER_SECRET_MARKERS):
        return True
    # Pure repeated characters (e.g., 0000000000000000)
    if len(set(stripped)) <= 2:
        return True
    return False


def _is_allowlisted_email(email: str) -> bool:
    _, _, domain = email.rpartition("@")
    domain_lower = domain.lower()
    return any(
        domain_lower == allowed or domain_lower.endswith(f".{allowed}")
        for allowed in ALLOWLISTED_EMAIL_DOMAINS
    )


# Patterns are intentionally written so this file does not match its own regexes.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{15,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("pem_private_key", re.compile(r"-{5}BEGIN [A-Z0-9 ]*PRIVATE KEY-{5}")),
)

AWS_SECRET_ASSIGN_RE = re.compile(
    r"""\bAWS_SECRET_ACCESS_KEY\s*[:=]\s*(['"]?)([^\s'"#]+)\1"""
)

AWS_ACCOUNT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_account_in_s3_uri", re.compile(r"s3://[^\s\"'<>]*(?<!\d)\d{12}(?!\d)")),
    ("aws_account_in_ecr_uri", re.compile(r"(?<!\d)\d{12}\.dkr\.ecr\.")),
    (
        "aws_account_in_arn",
        re.compile(r"arn:aws[a-z-]*:[a-z0-9-]+:[a-z0-9-]*:\d{12}:"),
    ),
)

PERSONAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("ec2_user_path", re.compile(r"/home/ec2[-]user\b")),
    ("workspaces_path", re.compile(r"/workspaces/[A-Za-z0-9._-]+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\+Users\\+[A-Za-z0-9._-]+")),
    ("ec2_internal_host", re.compile(r"[A-Za-z0-9._-]+\.ec2\.internal\b")),
    ("legacy_handle", _build_legacy_handle_regex()),
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def iter_repo_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        current = Path(dirpath)
        for filename in sorted(filenames):
            if filename in EXCLUDED_FILES:
                continue
            yield current / filename


def check_forbidden_artifact(path: Path, rel_path: str) -> list[Finding]:
    findings: list[Finding] = []
    if path.name in FORBIDDEN_FILENAMES:
        findings.append(
            Finding(
                category="forbidden_artifact",
                path=rel_path,
                line=None,
                detail=f"Forbidden legacy/secret file present: {path.name}",
            )
        )
    if path.suffix.lower() == ".mp4":
        findings.append(
            Finding(
                category="forbidden_media",
                path=rel_path,
                line=None,
                detail="Forbidden .mp4 video artifact present in repository",
            )
        )
    return findings


def check_text_content(path: Path, rel_path: str) -> list[Finding]:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [
            Finding(
                category="read_error",
                path=rel_path,
                line=None,
                detail=f"Unable to read file: {exc}",
            )
        ]

    if b"\x00" in raw:
        return []

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return []

    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line):
                findings.append(
                    Finding(
                        category="secret",
                        path=rel_path,
                        line=line_no,
                        detail=f"{label} detected: {_redact(match.group(0))}",
                    )
                )

        for match in AWS_SECRET_ASSIGN_RE.finditer(line):
            candidate = match.group(2)
            if not _is_placeholder_secret(candidate):
                findings.append(
                    Finding(
                        category="secret",
                        path=rel_path,
                        line=line_no,
                        detail=f"hardcoded AWS_SECRET_ACCESS_KEY detected: {_redact(candidate)}",
                    )
                )

        for label, pattern in AWS_ACCOUNT_PATTERNS:
            for match in pattern.finditer(line):
                findings.append(
                    Finding(
                        category="aws_account_id",
                        path=rel_path,
                        line=line_no,
                        detail=f"{label} detected: {_redact(match.group(0))}",
                    )
                )

        for label, pattern in PERSONAL_PATH_PATTERNS:
            for match in pattern.finditer(line):
                findings.append(
                    Finding(
                        category="personal_identifier",
                        path=rel_path,
                        line=line_no,
                        detail=f"{label} detected: {_redact(match.group(0))}",
                    )
                )

        for match in EMAIL_RE.finditer(line):
            email = match.group(0)
            if not _is_allowlisted_email(email):
                findings.append(
                    Finding(
                        category="email",
                        path=rel_path,
                        line=line_no,
                        detail=f"unredacted email detected: {_redact(email)}",
                    )
                )

    return findings


def check_notebook_cleanliness(path: Path, rel_path: str) -> list[Finding]:
    if path.suffix.lower() != ".ipynb":
        return []

    findings: list[Finding] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [
            Finding(
                category="notebook_invalid_json",
                path=rel_path,
                line=None,
                detail=f"Invalid notebook JSON: {exc}",
            )
        ]

    metadata = data.get("metadata", {})
    if isinstance(metadata, dict) and "widgets" in metadata:
        findings.append(
            Finding(
                category="notebook_widgets",
                path=rel_path,
                line=None,
                detail="Top-level metadata contains 'widgets' state bloat",
            )
        )

    cells = data.get("cells", [])
    if isinstance(cells, list):
        for idx, cell in enumerate(cells):
            if not isinstance(cell, dict) or cell.get("cell_type") != "code":
                continue
            outputs = cell.get("outputs")
            if outputs:
                findings.append(
                    Finding(
                        category="notebook_outputs",
                        path=rel_path,
                        line=None,
                        detail=f"Code cell {idx} has {len(outputs)} non-empty output(s)",
                    )
                )
            if cell.get("execution_count") is not None:
                findings.append(
                    Finding(
                        category="notebook_execution_count",
                        path=rel_path,
                        line=None,
                        detail=f"Code cell {idx} has non-null execution_count",
                    )
                )

    return findings


def check_gif_budget(root: Path) -> list[Finding]:
    gif_path = root / "assets" / "images" / "demo.gif"
    if not gif_path.exists():
        return []

    rel_path = gif_path.relative_to(root).as_posix()
    findings: list[Finding] = []
    size_bytes = gif_path.stat().st_size
    if size_bytes > GIF_MAX_BYTES:
        findings.append(
            Finding(
                category="gif_budget",
                path=rel_path,
                line=None,
                detail=(
                    f"GIF size {size_bytes:,} bytes exceeds "
                    f"2 MB budget ({GIF_MAX_BYTES:,} bytes)"
                ),
            )
        )

    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return findings

    try:
        with Image.open(gif_path) as img:
            width = img.width
            n_frames = getattr(img, "n_frames", 1)
            if width > GIF_MAX_WIDTH:
                findings.append(
                    Finding(
                        category="gif_budget",
                        path=rel_path,
                        line=None,
                        detail=f"GIF width {width}px exceeds {GIF_MAX_WIDTH}px budget",
                    )
                )
            if n_frames > GIF_MAX_FRAMES:
                findings.append(
                    Finding(
                        category="gif_budget",
                        path=rel_path,
                        line=None,
                        detail=f"GIF frame count {n_frames} exceeds {GIF_MAX_FRAMES} budget",
                    )
                )
    except OSError as exc:
        findings.append(
            Finding(
                category="gif_budget",
                path=rel_path,
                line=None,
                detail=f"Unable to inspect GIF image metadata: {exc}",
            )
        )

    return findings


def audit_repository(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in iter_repo_files(root):
        rel_path = path.relative_to(root).as_posix()
        findings.extend(check_forbidden_artifact(path, rel_path))
        findings.extend(check_notebook_cleanliness(path, rel_path))
        findings.extend(check_text_content(path, rel_path))
    findings.extend(check_gif_budget(root))
    return findings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Audit repository hygiene (secrets, PII, notebooks, media budgets)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Repository root directory to scan (default: repo root).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        print(f"ERROR: root path is not a directory: {root}", file=sys.stderr)
        return 1

    findings = audit_repository(root)
    if args.as_json:
        payload = {
            "status": "pass" if not findings else "fail",
            "finding_count": len(findings),
            "findings": [
                {
                    "category": f.category,
                    "path": f.path,
                    "line": f.line,
                    "detail": f.detail,
                }
                for f in findings
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif not findings:
        print("OK: repository hygiene audit passed with 0 findings.")
    else:
        print(f"FAIL: repository hygiene audit found {len(findings)} issue(s):")
        for finding in findings:
            loc = f"{finding.path}:{finding.line}" if finding.line is not None else finding.path
            print(f"  - [{finding.category}] {loc}: {finding.detail}")

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
