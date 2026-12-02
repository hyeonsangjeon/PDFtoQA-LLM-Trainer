"""Tests for the repository security, PII, notebook, and media hygiene auditor."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_repo_hygiene.py"


def _run_audit(target_root: Path) -> tuple[int, dict[str, object]]:
    proc = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), "--root", str(target_root), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(proc.stdout)
    return proc.returncode, payload


def _make_clean_notebook() -> dict[str, object]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('clean notebook')\n"],
            }
        ],
    }


def test_hygiene_audit_passes_on_real_repo_root() -> None:
    rc, payload = _run_audit(REPO_ROOT)
    assert rc == 0, f"Unexpected hygiene findings: {payload['findings']}"
    assert payload["status"] == "pass"
    assert payload["finding_count"] == 0


def test_hygiene_audit_passes_on_clean_synthetic_repo(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        'CONTACT = "maintainer@example.com"\n'
        'AWS_SECRET_ACCESS_KEY = "<your_secret_key>"\n',
        encoding="utf-8",
    )
    (tmp_path / "clean.ipynb").write_text(
        json.dumps(_make_clean_notebook(), indent=2),
        encoding="utf-8",
    )

    rc, payload = _run_audit(tmp_path)
    assert rc == 0
    assert payload["status"] == "pass"
    assert payload["finding_count"] == 0


def test_hygiene_audit_catches_fake_aws_access_key(tmp_path: Path) -> None:
    synthetic_key = "AKIA" + "1234567890ABCDEF"
    (tmp_path / "leaked_creds.py").write_text(
        f'ACCESS_KEY = "{synthetic_key}"\n',
        encoding="utf-8",
    )

    rc, payload = _run_audit(tmp_path)
    assert rc == 1
    findings = payload["findings"]
    assert isinstance(findings, list)
    assert any(
        f["category"] == "secret" and "aws_access_key" in str(f["detail"]) for f in findings
    )
    # Audit output must redact the leaked value instead of echoing it verbatim.
    assert synthetic_key not in json.dumps(payload)


def test_hygiene_audit_catches_aws_account_id_in_s3_uri(tmp_path: Path) -> None:
    synthetic_s3_uri = "s3://" + "bucket-" + "123456789012" + "/path/data.jsonl"
    (tmp_path / "config.yaml").write_text(f"output_uri: {synthetic_s3_uri}\n", encoding="utf-8")

    rc, payload = _run_audit(tmp_path)
    assert rc == 1
    findings = payload["findings"]
    assert isinstance(findings, list)
    assert any(
        f["category"] == "aws_account_id" and "aws_account_in_s3_uri" in str(f["detail"])
        for f in findings
    )


def test_hygiene_audit_catches_personal_workstation_path(tmp_path: Path) -> None:
    synthetic_path = "/" + "Users" + "/alice/secret/project"
    (tmp_path / "notes.txt").write_text(f"local_dir={synthetic_path}\n", encoding="utf-8")

    rc, payload = _run_audit(tmp_path)
    assert rc == 1
    findings = payload["findings"]
    assert isinstance(findings, list)
    assert any(
        f["category"] == "personal_identifier" and "macos_user_path" in str(f["detail"])
        for f in findings
    )


def test_hygiene_audit_catches_dirty_notebook_outputs_and_widgets(tmp_path: Path) -> None:
    dirty_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "widgets": {"application/vnd.jupyter.widget-state+json": {"state": {}}},
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["stale output\n"],
                    }
                ],
                "source": ["print('hello')\n"],
            }
        ],
    }
    (tmp_path / "dirty.ipynb").write_text(json.dumps(dirty_nb, indent=2), encoding="utf-8")

    rc, payload = _run_audit(tmp_path)
    assert rc == 1
    findings = payload["findings"]
    assert isinstance(findings, list)
    categories = {f["category"] for f in findings}
    assert "notebook_widgets" in categories
    assert "notebook_outputs" in categories
    assert "notebook_execution_count" in categories


def test_hygiene_audit_catches_forbidden_mp4_file(tmp_path: Path) -> None:
    (tmp_path / "recording.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")

    rc, payload = _run_audit(tmp_path)
    assert rc == 1
    findings = payload["findings"]
    assert isinstance(findings, list)
    assert any(f["category"] == "forbidden_media" for f in findings)
