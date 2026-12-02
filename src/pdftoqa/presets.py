"""Provider presets and strict loopback SSRF validation for air-gapped PDFtoQA."""

from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

ProviderKind = Literal["local_openai", "mock", "cloud_bedrock", "cloud_openai"]

_IPV4_LINK_LOCAL = ipaddress.IPv4Network("169.254.0.0/16")
_IPV6_LINK_LOCAL = ipaddress.IPv6Network("fe80::/10")
_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "169.254.169.254",
    }
)


class SSRFValidationError(ValueError):
    """Raised when an LLM endpoint URL violates loopback or SSRF safety rules."""


@dataclass(frozen=True)
class ProviderPreset:
    """Declarative configuration preset for a local, mock, or cloud LLM backend."""

    name: str
    kind: ProviderKind
    base_url: str | None
    default_model: str
    requires_api_key: bool
    allow_remote_default: bool
    description: str


@dataclass(frozen=True)
class ResolvedProviderConfig:
    """Validated runtime provider configuration ready for inference calls."""

    preset: str
    kind: ProviderKind
    base_url: str | None
    model: str
    api_key: str | None
    allow_remote: bool
    aws_region: str | None = None


PRESETS: dict[str, ProviderPreset] = {
    "ollama": ProviderPreset(
        name="ollama",
        kind="local_openai",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5:7b-instruct",
        requires_api_key=False,
        allow_remote_default=False,
        description="Local Ollama OpenAI-compatible server (loopback air-gapped default).",
    ),
    "mlx": ProviderPreset(
        name="mlx",
        kind="local_openai",
        base_url="http://127.0.0.1:8080/v1",
        default_model="mlx-community/Qwen2.5-7B-Instruct-4bit",
        requires_api_key=False,
        allow_remote_default=False,
        description="Apple Silicon mlx_lm.server OpenAI-compatible local endpoint.",
    ),
    "vllm": ProviderPreset(
        name="vllm",
        kind="local_openai",
        base_url="http://127.0.0.1:8000/v1",
        default_model="Qwen/Qwen2.5-7B-Instruct",
        requires_api_key=False,
        allow_remote_default=False,
        description="Local vLLM OpenAI-compatible inference server.",
    ),
    "mock": ProviderPreset(
        name="mock",
        kind="mock",
        base_url=None,
        default_model="deterministic-offline-mock-v1",
        requires_api_key=False,
        allow_remote_default=False,
        description="100% offline deterministic mock generator for demos, make eval, and CI.",
    ),
    "bedrock": ProviderPreset(
        name="bedrock",
        kind="cloud_bedrock",
        base_url=None,
        default_model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        requires_api_key=False,
        allow_remote_default=False,
        description="Optional AWS Bedrock adapter (requires --allow-remote and boto3).",
    ),
    "openai-compat": ProviderPreset(
        name="openai-compat",
        kind="cloud_openai",
        base_url=None,
        default_model="gpt-4o-mini",
        requires_api_key=True,
        allow_remote_default=False,
        description=(
            "Custom remote OpenAI-compatible endpoint "
            "(requires --base-url and --allow-remote)."
        ),
    ),
}


def list_presets() -> list[ProviderPreset]:
    """Return all registered provider presets in deterministic display order."""
    return list(PRESETS.values())


def _unwrap_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:169.254.169.254) for uniform checks."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _assert_not_blocked_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    context: str,
) -> None:
    """Unconditionally reject cloud metadata, link-local, unspecified, and multicast IPs."""
    candidate = _unwrap_ip(ip)
    if (
        candidate.is_link_local
        or (isinstance(candidate, ipaddress.IPv4Address) and candidate in _IPV4_LINK_LOCAL)
        or (isinstance(candidate, ipaddress.IPv6Address) and candidate in _IPV6_LINK_LOCAL)
    ):
        raise SSRFValidationError(
            f"Blocked link-local / cloud metadata address '{ip}' ({context}). "
            "Link-local ranges (169.254.0.0/16, fe80::/10) are unconditionally forbidden."
        )
    if candidate.is_unspecified:
        raise SSRFValidationError(
            f"Blocked unspecified bind address '{ip}' ({context}). "
            "Addresses 0.0.0.0 and :: are unconditionally forbidden."
        )
    if candidate.is_multicast:
        raise SSRFValidationError(
            f"Blocked multicast address '{ip}' ({context})."
        )


def _is_loopback_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True iff the address (or its IPv4-mapped counterpart) is strictly loopback."""
    return _unwrap_ip(ip).is_loopback


def _resolve_host_ips(
    hostname: str,
    port: int,
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resolve a hostname to unique IP objects via socket.getaddrinfo."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SSRFValidationError(
            f"Failed to resolve hostname '{hostname}' for SSRF validation: {exc}"
        ) from exc

    resolved: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        if raw_ip in seen:
            continue
        seen.add(raw_ip)
        try:
            resolved.append(ipaddress.ip_address(raw_ip))
        except ValueError as exc:
            raise SSRFValidationError(
                f"Hostname '{hostname}' resolved to invalid IP literal '{raw_ip}'."
            ) from exc

    if not resolved:
        raise SSRFValidationError(
            f"Hostname '{hostname}' did not resolve to any IP addresses."
        )
    return resolved


def validate_endpoint_url(
    url: str,
    *,
    allow_remote: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate an HTTP(S) LLM endpoint URL against loopback and SSRF guardrails.

    Rules enforced:
    1. Only ``http`` and ``https`` schemes are permitted.
    2. Embedded credentials (``user:pass@host``) are forbidden.
    3. A non-empty hostname and valid port (if specified) are required.
    4. Cloud metadata hostnames, link-local ranges (``169.254.0.0/16``, ``fe80::/10``),
       unspecified addresses (``0.0.0.0``, ``::``), and multicast addresses are blocked
       unconditionally even when ``allow_remote=True``.
    5. When ``allow_remote=False``, only ``localhost`` or loopback IP literals
       (``127.0.0.0/8``, ``::1``) are allowed; when ``resolve_dns=True``, all resolved
       IPs for ``localhost`` are also verified to be loopback.
    6. When ``allow_remote=True``, non-IP hostnames are still DNS-checked (when
       ``resolve_dns=True``) to ensure they do not resolve to link-local or unspecified IPs.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFValidationError("Endpoint URL must be a non-empty string.")

    cleaned = url.strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise SSRFValidationError("Endpoint URL must not contain whitespace or control characters.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise SSRFValidationError(
            f"Unsupported URL scheme '{parsed.scheme or '<empty>'}'. "
            "Only 'http' and 'https' endpoints are allowed."
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SSRFValidationError(
            "Endpoint URL must not contain embedded username/password credentials."
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise SSRFValidationError(f"Endpoint URL contains an invalid port: {exc}") from exc

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise SSRFValidationError("Endpoint URL must include a non-empty hostname.")

    if "%" in raw_hostname:
        raise SSRFValidationError(
            f"Endpoint hostname '{raw_hostname}' contains an IPv6 zone identifier, "
            "which is forbidden."
        )

    hostname = raw_hostname.rstrip(".").lower()
    if not hostname:
        raise SSRFValidationError("Endpoint URL must include a valid hostname.")

    if hostname in _BLOCKED_METADATA_HOSTS or hostname.endswith(".metadata.google.internal"):
        raise SSRFValidationError(
            f"Blocked cloud metadata hostname '{hostname}'. "
            "Metadata endpoints are unconditionally forbidden."
        )

    effective_port = port if port is not None else (443 if scheme == "https" else 80)

    parsed_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    try:
        parsed_ip = ipaddress.ip_address(hostname)
    except ValueError:
        parsed_ip = None

    if parsed_ip is not None:
        _assert_not_blocked_ip(parsed_ip, context=f"endpoint literal '{hostname}'")
        if not allow_remote and not _is_loopback_ip(parsed_ip):
            scope = "private/LAN" if _unwrap_ip(parsed_ip).is_private else "non-loopback"
            raise SSRFValidationError(
                f"Blocked {scope} IP '{hostname}' in air-gapped loopback mode. "
                "Local presets only permit loopback addresses (127.0.0.0/8, ::1, localhost) "
                "unless --allow-remote is explicitly passed."
            )
        return cleaned.rstrip("/")

    if not allow_remote:
        if hostname != "localhost":
            raise SSRFValidationError(
                f"Blocked remote hostname '{hostname}' in air-gapped loopback mode. "
                "Local presets only permit 'localhost' or loopback IP literals "
                "(127.0.0.0/8, ::1) unless --allow-remote is explicitly passed."
            )
        if resolve_dns:
            resolved_ips = _resolve_host_ips(hostname, effective_port)
            for resolved_ip in resolved_ips:
                _assert_not_blocked_ip(resolved_ip, context=f"resolved '{hostname}'")
                if not _is_loopback_ip(resolved_ip):
                    raise SSRFValidationError(
                        f"Hostname 'localhost' resolved to non-loopback address '{resolved_ip}'. "
                        "Refusing connection to protect against /etc/hosts or DNS tampering."
                    )
        return cleaned.rstrip("/")

    # allow_remote=True for non-IP hostnames: still block metadata/link-local/unspecified targets.
    if resolve_dns:
        resolved_ips = _resolve_host_ips(hostname, effective_port)
        for resolved_ip in resolved_ips:
            _assert_not_blocked_ip(resolved_ip, context=f"resolved '{hostname}'")

    return cleaned.rstrip("/")


def resolve_provider_config(
    preset: str,
    base_url: str | None = None,
    model: str | None = None,
    allow_remote: bool = False,
    api_key: str | None = None,
    resolve_dns: bool = True,
    aws_region: str | None = None,
) -> ResolvedProviderConfig:
    """Resolve and validate a provider preset plus CLI/environment overrides."""
    preset_key = preset.strip().lower()
    if preset_key not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown provider preset '{preset}'. Available presets: {available}")

    spec = PRESETS[preset_key]
    resolved_model = (model or spec.default_model).strip()
    if not resolved_model:
        raise ValueError(f"Model name for preset '{preset_key}' must be non-empty.")

    if spec.kind == "mock":
        return ResolvedProviderConfig(
            preset=spec.name,
            kind="mock",
            base_url=None,
            model=resolved_model,
            api_key=None,
            allow_remote=False,
        )

    if spec.kind == "cloud_bedrock":
        if not allow_remote:
            raise SSRFValidationError(
                "Preset 'bedrock' sends PDF chunks to remote AWS Bedrock APIs. "
                "Pass --allow-remote explicitly to opt in."
            )
        region = (
            aws_region
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        return ResolvedProviderConfig(
            preset=spec.name,
            kind="cloud_bedrock",
            base_url=None,
            model=resolved_model,
            api_key=None,
            allow_remote=True,
            aws_region=region,
        )

    effective_allow_remote = allow_remote or spec.allow_remote_default
    effective_url = base_url if base_url is not None else spec.base_url

    if spec.kind == "cloud_openai":
        if not effective_url:
            raise ValueError(
                "Preset 'openai-compat' requires an explicit --base-url."
            )
        if not effective_allow_remote:
            raise SSRFValidationError(
                "Preset 'openai-compat' targets a custom remote endpoint. "
                "Pass --allow-remote explicitly to opt in."
            )
        validated_url = validate_endpoint_url(
            effective_url,
            allow_remote=True,
            resolve_dns=resolve_dns,
        )
        resolved_key = (
            api_key
            or os.environ.get("PDFTOQA_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        return ResolvedProviderConfig(
            preset=spec.name,
            kind="cloud_openai",
            base_url=validated_url,
            model=resolved_model,
            api_key=resolved_key,
            allow_remote=True,
        )

    # Local OpenAI-compatible presets: ollama, mlx, vllm.
    assert effective_url is not None
    validated_url = validate_endpoint_url(
        effective_url,
        allow_remote=effective_allow_remote,
        resolve_dns=resolve_dns,
    )
    resolved_key = api_key or os.environ.get("PDFTOQA_API_KEY")
    return ResolvedProviderConfig(
        preset=spec.name,
        kind="local_openai",
        base_url=validated_url,
        model=resolved_model,
        api_key=resolved_key,
        allow_remote=effective_allow_remote,
    )
