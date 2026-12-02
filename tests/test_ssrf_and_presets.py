"""Tests for provider preset resolution and strict loopback SSRF validation."""

from __future__ import annotations

import socket

import pytest

from pdftoqa.presets import (
    PRESETS,
    SSRFValidationError,
    list_presets,
    resolve_provider_config,
    validate_endpoint_url,
)


def test_list_presets_contains_all_expected_backends() -> None:
    names = [preset.name for preset in list_presets()]
    assert set(names) == {"ollama", "mlx", "vllm", "mock", "bedrock", "openai-compat"}
    assert len(names) == len(PRESETS)


@pytest.mark.parametrize(
    ("preset_name", "expected_kind", "expected_url", "expected_model"),
    [
        ("ollama", "local_openai", "http://127.0.0.1:11434/v1", "qwen2.5:7b-instruct"),
        (
            "mlx",
            "local_openai",
            "http://127.0.0.1:8080/v1",
            "mlx-community/Qwen2.5-7B-Instruct-4bit",
        ),
        ("vllm", "local_openai", "http://127.0.0.1:8000/v1", "Qwen/Qwen2.5-7B-Instruct"),
        ("mock", "mock", None, "deterministic-offline-mock-v1"),
    ],
)
def test_resolve_local_and_mock_presets(
    preset_name: str,
    expected_kind: str,
    expected_url: str | None,
    expected_model: str,
) -> None:
    cfg = resolve_provider_config(preset_name)
    assert cfg.preset == preset_name
    assert cfg.kind == expected_kind
    assert cfg.base_url == expected_url
    assert cfg.model == expected_model
    assert cfg.allow_remote is False


def test_resolve_preset_overrides_and_validation() -> None:
    cfg = resolve_provider_config(
        "  OLLAMA  ",
        base_url="http://127.0.0.1:11435/v1/",
        model="llama3.2:3b",
    )
    assert cfg.preset == "ollama"
    assert cfg.base_url == "http://127.0.0.1:11435/v1"
    assert cfg.model == "llama3.2:3b"

    with pytest.raises(ValueError, match="Unknown provider preset"):
        resolve_provider_config("nonexistent-backend")

    with pytest.raises(ValueError, match="Model name"):
        resolve_provider_config("ollama", model="   ")


def test_bedrock_preset_requires_allow_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    with pytest.raises(SSRFValidationError, match="--allow-remote"):
        resolve_provider_config("bedrock")

    cfg = resolve_provider_config("bedrock", allow_remote=True, aws_region="ap-northeast-2")
    assert cfg.preset == "bedrock"
    assert cfg.kind == "cloud_bedrock"
    assert cfg.base_url is None
    assert cfg.allow_remote is True
    assert cfg.aws_region == "ap-northeast-2"

    default_cfg = resolve_provider_config("bedrock", allow_remote=True)
    assert default_cfg.aws_region == "us-east-1"


def test_openai_compat_requires_base_url_and_allow_remote() -> None:
    with pytest.raises(ValueError, match="--base-url"):
        resolve_provider_config("openai-compat", allow_remote=True, resolve_dns=False)

    with pytest.raises(SSRFValidationError, match="--allow-remote"):
        resolve_provider_config(
            "openai-compat",
            base_url="https://api.example.com/v1",
            allow_remote=False,
            resolve_dns=False,
        )

    synthetic_key = "test-placeholder-" + "token"
    cfg = resolve_provider_config(
        "openai-compat",
        base_url="https://api.example.com/v1/",
        allow_remote=True,
        api_key=synthetic_key,
        resolve_dns=False,
    )
    assert cfg.preset == "openai-compat"
    assert cfg.kind == "cloud_openai"
    assert cfg.base_url == "https://api.example.com/v1"
    assert cfg.allow_remote is True
    assert cfg.api_key == synthetic_key


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1"),
        ("http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1"),
        ("http://localhost:8080/v1", "http://localhost:8080/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
        ("http://127.0.1.5:11434/v1", "http://127.0.1.5:11434/v1"),
    ],
)
def test_validate_endpoint_url_accepts_loopback_allowlist(
    raw_url: str,
    expected: str,
) -> None:
    assert validate_endpoint_url(raw_url, allow_remote=False) == expected


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://192.168.1.10:11434/v1",
        "http://10.0.0.5:8000/v1",
        "http://172.16.0.25:8000/v1",
        "https://api.example.com/v1",
        "file:///etc/passwd",
        "gopher://127.0.0.1:11434/",
        "ftp://127.0.0.1:21/v1",
        "http://user:pass@127.0.0.1:11434/v1",
        "http://token@localhost:11434/v1",
        "http://[::ffff:169.254.169.254]/v1",
        "http://[::ffff:192.168.1.10]:8000/v1",
        "",
        "   ",
        "http://127.0.0.1:11434/v1\nX-Injected: 1",
    ],
)
def test_validate_endpoint_url_blocks_ssrf_in_airgap_mode(blocked_url: str) -> None:
    with pytest.raises(SSRFValidationError):
        validate_endpoint_url(blocked_url, allow_remote=False)


def test_validate_endpoint_url_blocks_dns_tampered_localhost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _tampered_lan_getaddrinfo(*args: object, **kwargs: object) -> list[tuple[object, ...]]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.50", 8080)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _tampered_lan_getaddrinfo)
    with pytest.raises(SSRFValidationError, match="non-loopback"):
        validate_endpoint_url("http://localhost:8080/v1", allow_remote=False, resolve_dns=True)

    def _tampered_metadata_getaddrinfo(
        *args: object,
        **kwargs: object,
    ) -> list[tuple[object, ...]]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _tampered_metadata_getaddrinfo)
    with pytest.raises(SSRFValidationError, match="link-local"):
        validate_endpoint_url("http://localhost:8080/v1", allow_remote=False, resolve_dns=True)


@pytest.mark.parametrize(
    "always_blocked_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://[fe80::1]:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://[::]:8000/v1",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://sub.metadata.google.internal/computeMetadata/v1/",
        "http://metadata.goog/computeMetadata/v1/",
        "http://[::ffff:169.254.169.254]/v1",
        "http://224.0.0.1:8000/v1",
    ],
)
def test_validate_endpoint_url_unconditionally_blocks_metadata_and_link_local(
    always_blocked_url: str,
) -> None:
    with pytest.raises(SSRFValidationError):
        validate_endpoint_url(always_blocked_url, allow_remote=True, resolve_dns=False)


def test_validate_endpoint_url_blocks_dns_rebinding_to_metadata_even_with_allow_remote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _rebinding_getaddrinfo(*args: object, **kwargs: object) -> list[tuple[object, ...]]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443)),
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _rebinding_getaddrinfo)
    with pytest.raises(SSRFValidationError, match="link-local"):
        validate_endpoint_url("https://api.example.com/v1", allow_remote=True, resolve_dns=True)


def test_validate_endpoint_url_allows_clean_remote_https_when_opted_in() -> None:
    assert (
        validate_endpoint_url(
            "https://api.example.com/v1/",
            allow_remote=True,
            resolve_dns=False,
        )
        == "https://api.example.com/v1"
    )
