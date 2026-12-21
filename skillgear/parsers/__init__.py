"""Harness parser registry for discovering and parsing sessions across profiles."""

from __future__ import annotations

from pathlib import Path

from ..models import ProfileConfig, SessionRecord
from .antigravity import discover_antigravity_logs, parse_antigravity_session
from .claude import discover_claude_logs, parse_claude_session
from .codex import discover_codex_logs, parse_codex_session
from .pi import discover_pi_logs, parse_pi_session


def discover_profile_logs(profile: ProfileConfig) -> list[Path]:
    """Discover session transcript paths for `profile`."""
    if not profile.enabled:
        return []
    if profile.kind == "claude":
        return discover_claude_logs(profile)
    if profile.kind == "codex":
        return discover_codex_logs(profile)
    if profile.kind == "antigravity-cli":
        return discover_antigravity_logs(profile)
    if profile.kind == "pi":
        return discover_pi_logs(profile)
    return []


def parse_profile_session(path: Path, profile: ProfileConfig) -> SessionRecord:
    """Parse a single session file according to `profile.kind`."""
    if profile.kind == "claude":
        return parse_claude_session(path, profile)
    if profile.kind == "codex":
        return parse_codex_session(path, profile)
    if profile.kind == "antigravity-cli":
        return parse_antigravity_session(path, profile)
    if profile.kind == "pi":
        return parse_pi_session(path, profile)
    raise ValueError(f"Unsupported profile harness kind: {profile.kind}")
