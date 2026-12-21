"""Tests for Agent Hub manifest loading, configurable paths, and isolated $HOME handling."""

from __future__ import annotations

import json
from pathlib import Path

from skillgear.config import load_manifest, load_skillgear_config, load_yaml_text, resolve_user_home


def test_manifest_parses_with_both_pyyaml_and_stdlib_fallback(synthetic_env: dict[str, Path]) -> None:
    manifest_text = synthetic_env["manifest_path"].read_text(encoding="utf-8")
    parsed_default = load_yaml_text(manifest_text, force_stdlib=False)
    parsed_stdlib = load_yaml_text(manifest_text, force_stdlib=True)

    assert parsed_default == parsed_stdlib
    assert parsed_stdlib["name"] == "synthetic-hub"
    assert parsed_stdlib["targets"]["claude"]["exclude"] == ["execgear"]
    assert parsed_stdlib["profiles"]["agy01"]["kind"] == "antigravity-cli"


def test_isolated_home_trap_does_not_corrupt_tilde_expansion(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    isolated_home = tmp_path / "isolated-agy-session-home"
    isolated_home.mkdir()
    fake_env = {"HOME": str(isolated_home)}

    resolved = resolve_user_home(manifest_path=synthetic_env["manifest_path"], env=fake_env)
    assert resolved == synthetic_env["user_home"].resolve()

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"], env=fake_env)
    by_name = {p.name: p for p in cfg.profiles}
    assert "codex_off" not in by_name
    assert by_name["claude"].home == synthetic_env["claude_home"].resolve()
    assert by_name["codex00"].home == synthetic_env["codex00"].resolve()
    assert by_name["codex01"].home == synthetic_env["codex01"].resolve()
    assert by_name["agy00"].antigravity_root() == (
        synthetic_env["user_home"] / ".gemini" / "antigravity-cli"
    ).resolve()
    assert by_name["agy01"].antigravity_root() == (
        synthetic_env["agy01_home"] / ".gemini" / "antigravity-cli"
    ).resolve()
    assert by_name["pi_main"].pi_agent_dir() == synthetic_env["pi_agent"].resolve()


def test_include_disabled_and_config_file_overrides(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    manifest = load_manifest(
        synthetic_env["manifest_path"],
        synthetic_env["user_home"],
        include_disabled=True,
    )
    assert any(p.name == "codex_off" and not p.enabled for p in manifest.profiles)

    cfg_path = tmp_path / "skillgear.json"
    custom_codex = tmp_path / "custom-codex"
    custom_codex.mkdir()
    cfg_path.write_text(
        json.dumps(
            {
                "user_home": str(synthetic_env["user_home"]),
                "profiles": [
                    {"name": "codex_extra", "kind": "codex", "config_home": str(custom_codex)}
                ],
                "workspaces": [str(synthetic_env["workspace"])],
            }
        ),
        encoding="utf-8",
    )
    cfg = load_skillgear_config(
        config_path=cfg_path,
        use_manifest=False,
        discover_default_pi=False,
    )
    assert [p.name for p in cfg.profiles] == ["codex_extra"]
    assert cfg.workspaces == [synthetic_env["workspace"].resolve()]

    toml_path = tmp_path / "skillgear.toml"
    toml_path.write_text(
        f'user_home = "{synthetic_env["user_home"]}"\n'
        f'workspaces = ["{synthetic_env["workspace"]}"]\n',
        encoding="utf-8",
    )
    toml_cfg = load_skillgear_config(
        config_path=toml_path,
        use_manifest=False,
        discover_default_pi=False,
    )
    assert toml_cfg.user_home == synthetic_env["user_home"].resolve()
    assert toml_cfg.workspaces == [synthetic_env["workspace"].resolve()]


def test_configurable_harness_injected_patterns_from_config(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    from skillgear.indexer import run_index
    from tests.conftest import write_jsonl

    cfg_path = tmp_path / "custom-patterns.json"
    cfg_path.write_text(
        json.dumps(
            {
                "user_home": str(synthetic_env["user_home"]),
                "manifest_path": str(synthetic_env["manifest_path"]),
                "harness_injected_patterns": {
                    "claude": [
                        {
                            "name": "custom_claude_banner",
                            "pattern": r"(?is)\A\s*\[BOT BANNER\][\s\S]*?\[/BOT BANNER\]",
                            "mode": "strip_block",
                        }
                    ],
                    "codex": [
                        {"name": "bad_regex", "pattern": "[unclosed"},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    write_jsonl(
        synthetic_env["claude_home"] / "projects" / "-synth" / "banner.jsonl",
        [
            {
                "type": "user",
                "sessionId": "cl-banner",
                "cwd": str(synthetic_env["workspace"]),
                "timestamp": "2026-11-16T10:00:00Z",
                "message": {"role": "user", "content": "[BOT BANNER]\nNever push unverified branches.\n[/BOT BANNER]"},
            }
        ],
    )

    cfg = load_skillgear_config(config_path=cfg_path)
    assert any("bad_regex" in w for w in cfg.warnings)
    report = run_index(cfg, use_cache=False)
    assert report.summary.injected_signals_removed_by_pattern.get("claude:custom_claude_banner", 0) == 1
    assert not report.signals
