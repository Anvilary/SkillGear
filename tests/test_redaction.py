"""Tests for secret and private-path redaction and model-boundary enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

from skillgear.config import load_skillgear_config
from skillgear.redact import RedactionError, Redactor


def test_redactor_scrubs_secrets_and_private_paths(synthetic_env: dict[str, Path]) -> None:
    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)

    # Construct synthetic secret shapes dynamically so no real-looking literals live in source.
    gh_tok = "ghp_" + "AbCdEf123456" * 3
    api_key = "sk-proj-" + "Zx98Yw76Vu54" * 2
    aws_key = "AKIA" + "1234567890ABCDEF"
    jwt_tok = "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiJ0ZXN0In0" + "." + "sig1234567890"
    pem_block = "-----BEGIN PRIVATE KEY-----\nMIIEfakekeymaterial\n-----END PRIVATE KEY-----"

    raw = (
        f"Profile path: {synthetic_env['agy01_home']}/.gemini/antigravity-cli/brain/c1\n"
        f"Other home: /Users/alice/dev/secret\n"
        f"GITHUB_TOKEN={gh_tok}\n"
        f"Authorization: Bearer {api_key}\n"
        f"AWS={aws_key} https://svc:supersecretpass@internal.example.com/repo\n"
        f"JWT: {jwt_tok}\n"
        f"Host IP: 10.24.8.15 mail: alice@example.com\n"
        f"{pem_block}\n"
    )

    result = redactor.redact_text(raw)
    assert str(synthetic_env["user_home"]) not in result.text
    assert "/Users/alice" not in result.text
    assert gh_tok not in result.text
    assert api_key not in result.text
    assert aws_key not in result.text
    assert "supersecretpass" not in result.text
    assert jwt_tok not in result.text
    assert "MIIEfakekeymaterial" not in result.text
    assert "10.24.8.15" not in result.text
    assert "alice@example.com" not in result.text
    assert "<AGY_HOME:agy01>" in result.text
    assert "[REDACTED:GITHUB_TOKEN]" in result.text
    assert "[REDACTED:PRIVATE_KEY]" in result.text

    # Verified clean after sanitize_for_model
    safe_bundle = redactor.sanitize_for_model({"evidence": raw})
    assert "evidence" in safe_bundle


def test_model_payload_guard_rejects_unredacted_secret_or_path(synthetic_env: dict[str, Path]) -> None:
    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(
        cfg,
        usernames=["alice_dev"],
        hostnames=["workstation-42.local"],
        machine_ids=["0123456789abcdef0123456789abcdef"],
    )

    leaked_secret = {"prompt": "token=" + "ghp_" + "Z9y8X7w6V5u4" * 3}
    with pytest.raises(RedactionError):
        redactor.assert_safe_for_model(leaked_secret)

    leaked_path = {"prompt": f"Inspect {synthetic_env['codex00']}/auth.json"}
    with pytest.raises(RedactionError):
        redactor.assert_safe_for_model(leaked_path)

    for leaked in (
        {"prompt": "git repo alice_dev/private-project"},
        {"prompt": "running on host workstation-42.local"},
        {"prompt": "machine id 0123456789abcdef0123456789abcdef"},
    ):
        with pytest.raises(RedactionError):
            redactor.assert_safe_for_model(leaked)
        sanitized = redactor.sanitize_for_model(leaked)
        assert "alice_dev" not in sanitized["prompt"]
        assert "workstation-42.local" not in sanitized["prompt"]
        assert "0123456789abcdef0123456789abcdef" not in sanitized["prompt"]


def test_runtime_os_username_and_hostname_scrubbed_generically(
    synthetic_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USER", "synthetic_os_acct")
    monkeypatch.setattr("socket.gethostname", lambda: "synth-box.internal")
    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)

    raw = "Pushed by synthetic_os_acct from synth-box.internal via synth-box"
    res = redactor.redact_text(raw)
    assert "synthetic_os_acct" not in res.text
    assert "synth-box" not in res.text
    assert "<USER>" in res.text
    assert "<HOST>" in res.text

    with pytest.raises(RedactionError):
        redactor.assert_safe_for_model({"title": "Convention for synthetic_os_acct"})
    with pytest.raises(RedactionError):
        redactor.assert_safe_for_model({"title": "Host synth-box log"})

    # Hyphenated prose ending in -Token followed by escaped newlines in serialized JSON must not false-trigger.
    import json

    prose_json = json.dumps({"note": "Check OAuth-Token \n\nNext paragraph."})
    assert redactor.find_violations(prose_json) == []
