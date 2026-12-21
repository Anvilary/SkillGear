"""Tests for the incremental SQLite session index cache."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from skillgear.cache import SessionCache
from skillgear.config import load_skillgear_config
from skillgear.indexer import run_index
from skillgear.proposals import generate_proposals
from skillgear.redact import Redactor
from tests.conftest import write_jsonl


def test_incremental_cache_matches_uncached_and_invalidates_on_change(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    cl_log = synthetic_env["claude_home"] / "projects" / "-synth" / "sess-cache.jsonl"
    sub_log = synthetic_env["claude_home"] / "projects" / "-synth" / "sess-cache" / "subagents" / "sub.jsonl"
    write_jsonl(
        cl_log,
        [
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": "sess-cache",
                "cwd": str(synthetic_env["workspace"]),
                "timestamp": "2026-11-01T10:00:00Z",
                "message": {"role": "user", "content": "Run tests."},
            },
            {
                "type": "user",
                "uuid": "u2",
                "sessionId": "sess-cache",
                "timestamp": "2026-11-01T10:01:00Z",
                "message": {"role": "user", "content": "No, always run pytest -ra."},
            },
            {
                "type": "assistant",
                "timestamp": "2026-11-01T10:02:00Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest -ra"}}],
                },
            },
        ],
    )
    write_jsonl(
        synthetic_env["codex00"] / "sessions" / "2026" / "11" / "02" / "rollout-c.jsonl",
        [
            {"type": "session_meta", "timestamp": "2026-11-02T10:00:00Z", "payload": {"id": "cx-1", "cwd": str(synthetic_env["workspace"])}},
            {"type": "event_msg", "timestamp": "2026-11-02T10:00:01Z", "payload": {"type": "item_completed", "item": {"id": "k1", "type": "CommandExecution", "command": "pytest -ra", "exit_code": 0}}},
        ],
    )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    cache_dir = tmp_path / "private-cache"

    uncached = run_index(cfg, redactor=redactor, use_cache=False)
    cold = run_index(cfg, redactor=redactor, use_cache=True, cache_dir=cache_dir)
    warm = run_index(cfg, redactor=redactor, use_cache=True, cache_dir=cache_dir)

    assert cold.summary.to_dict() == uncached.summary.to_dict()
    assert warm.summary.to_dict() == uncached.summary.to_dict()
    assert [p.to_dict() for p in generate_proposals(warm, redactor, min_recurrence=2)] == [
        p.to_dict() for p in generate_proposals(uncached, redactor, min_recurrence=2)
    ]

    # Verify private permissions (0700 dir, 0600 db)
    assert stat.S_IMODE(os.stat(cache_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(cache_dir / "sessions.sqlite").st_mode) == 0o600

    # Adding a subagent file invalidates the cached Claude parent session
    write_jsonl(
        sub_log,
        [
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "sub1", "name": "Bash", "input": {"command": "ruff check ."}}],
                },
            }
        ],
    )
    updated = run_index(cfg, redactor=redactor, use_cache=True, cache_dir=cache_dir)
    assert updated.summary.subagent_files_merged == 1
    assert updated.summary.total_commands == uncached.summary.total_commands + 1

    # Schema version mismatch invalidates cache lookup cleanly
    with SessionCache(cache_dir) as sc:
        assert sc.get(cl_log, cfg.profiles[0], schema_version=999) is None
