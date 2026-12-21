"""Synthetic fixture helpers for SkillGear tests (never touches real transcripts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def write_skill(
    root: Path,
    name: str,
    description: str,
    *,
    created_at: str | None = None,
    body: str = "## Rules\n- Follow the workflow.\n",
) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    fm_lines = ["---", f"name: {name}", f"description: {description}"]
    if created_at:
        fm_lines.append(f"created_at: {created_at}")
    fm_lines.append("---")
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("\n".join(fm_lines) + "\n\n" + body, encoding="utf-8")
    return skill_md


@pytest.fixture
def synthetic_env(tmp_path: Path) -> dict[str, Path]:
    """Create an isolated synthetic multi-profile filesystem tree under `tmp_path`."""
    user_home = tmp_path / "synthetic-user"
    manifest_dir = user_home / ".config" / "agent-hub"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    claude_home = user_home / ".claude"
    codex00 = user_home / ".codex00"
    codex01 = user_home / ".codex01"
    codex_disabled = user_home / ".codex_disabled"
    agy00_home = user_home
    agy01_home = user_home / ".local" / "share" / "agy01-profile" / "home"
    pi_agent = user_home / ".pi" / "agent"
    workspace = user_home / "Projects" / "demo-repo"

    for d in (
        claude_home / "projects",
        claude_home / "skills",
        codex00 / "sessions",
        codex00 / "skills",
        codex01 / "sessions",
        codex01 / "skills",
        codex_disabled / "sessions",
        agy00_home / ".gemini" / "antigravity-cli" / "brain",
        agy01_home / ".gemini" / "antigravity-cli" / "brain",
        agy01_home / ".gemini" / "antigravity-cli" / "skills",
        pi_agent / "sessions",
        pi_agent / "skills",
        workspace,
    ):
        d.mkdir(parents=True, exist_ok=True)

    manifest_path = manifest_dir / "manifest.yaml"
    manifest_path.write_text(
        """version: 1
name: synthetic-hub
skills:
  - commit-signing
targets:
  claude:
    exclude:
      - execgear
profiles:
  claude:
    kind: "claude"
    home: "~/.claude"
    enabled: true
  codex00:
    kind: "codex"
    config_home: "~/.codex00"
    enabled: true
  codex01:
    kind: "codex"
    config_home: "~/.codex01"
    enabled: true
  codex_off:
    kind: "codex"
    config_home: "~/.codex_disabled"
    enabled: false
  agy00:
    kind: "antigravity-cli"
    home: "~"
    enabled: true
  agy01:
    kind: "antigravity-cli"
    home: "~/.local/share/agy01-profile/home"
    enabled: true
  pi_main:
    kind: "pi"
    home: "~/.pi/agent"
    enabled: true
""",
        encoding="utf-8",
    )

    return {
        "user_home": user_home,
        "manifest_path": manifest_path,
        "claude_home": claude_home,
        "codex00": codex00,
        "codex01": codex01,
        "codex_disabled": codex_disabled,
        "agy00_home": agy00_home,
        "agy01_home": agy01_home,
        "pi_agent": pi_agent,
        "workspace": workspace,
    }
